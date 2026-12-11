#!/usr/bin/env python3
"""
FedMed-BN experiment runner.

Trains and evaluates, for each selected model:
    centralized  : one model on all data (upper bound)
    fedavg       : 3 clients, FedAvg, no DP
    dp           : 3 clients, DP-FedAvg (gradient clipping + Gaussian noise, Opacus)

It writes results using the SAME file names/columns that
notebooks/04_results_visualization.ipynb already expects, plus extra per-client
and per-entity artifacts for the thesis.

Works on CPU or GPU and is resumable: existing rows for a model are replaced,
other models are left untouched. Run one model/method at a time if you like.

Examples
--------
Quick smoke (minutes):
    python run_experiments.py --models banglabert --methods centralized \
        --epochs 1 --max-len 32 --limit-train 8

Full main model on CPU:
    python run_experiments.py --models banglabert --methods centralized,fedavg,dp

All four models, GPU:
    python run_experiments.py --models mt5,banglabert,bangla_bert_base,mbert \
        --methods centralized,fedavg,dp --rounds 20 --local-epochs 3
"""

import argparse
import json
import os
import pickle
import time
from collections import OrderedDict
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from tqdm.auto import tqdm

from config import (MODELS, ALL_MODEL_KEYS, DATA_DIR, BASE_DIR,
                    load_tokenizer, build_token_classification_model,
                    prepare_model_for_dp)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)

def sentence_key(sentence):
    return tuple(token.casefold() for token, _ in sentence)


# ----------------------------------------------------------------------------
# Serialization shim so notebook 04 can pickle.load our histories
# ----------------------------------------------------------------------------
class History:
    def __init__(self):
        self.losses_distributed = []
        self.metrics_distributed = {}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_bio_file(path):
    sentences, cur = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    sentences.append(cur)
                    cur = []
            else:
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    cur.append((parts[0], parts[1]))
    if cur:
        sentences.append(cur)
    return sentences


def tokenize_and_align_labels(sentences, tokenizer, tag2id, max_length):
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for sentence in sentences:
        tokens, tags = zip(*sentence)
        enc = tokenizer(tokens, is_split_into_words=True, truncation=True,
                        padding="max_length", max_length=max_length)
        word_ids = enc.word_ids()
        label_ids, prev = [], None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != prev:
                label_ids.append(tag2id.get(tags[word_idx], tag2id["O"]))
            else:
                label_ids.append(-100)
            prev = word_idx
        out["input_ids"].append(enc["input_ids"])
        out["attention_mask"].append(enc["attention_mask"])
        out["labels"].append(label_ids)
    return out


class NERDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}

    def __len__(self):
        return len(self.encodings["input_ids"])


def build_loader(sentences, tokenizer, tag2id, max_length, batch_size,
                 shuffle, generator=None):
    enc = tokenize_and_align_labels(sentences, tokenizer, tag2id, max_length)
    return DataLoader(NERDataset(enc), batch_size=batch_size, shuffle=shuffle,
                      generator=generator)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def compute_metrics(all_preds, all_labels, id2tag):
    true_preds, true_labels = [], []
    correct = total = 0
    for pred, label in zip(all_preds, all_labels):
        p_row, l_row = [], []
        for p, l in zip(pred, label):
            if l == -100:
                continue
            l_row.append(id2tag[int(l)])
            p_row.append(id2tag[int(p)])
            correct += int(p == l)
            total += 1
        true_preds.append(p_row)
        true_labels.append(l_row)
    report = classification_report(true_labels, true_preds, output_dict=True,
                                   mode="strict", scheme=IOB2, zero_division=0)
    fields = ("precision", "recall", "f1-score", "support")
    empty = dict.fromkeys(fields, 0.0)
    entity_types = sorted({tag[2:] for tag in id2tag.values() if tag.startswith("B-")})
    per_entity = {entity: {k: float(report.get(entity, empty)[k]) for k in fields}
                  for entity in entity_types}
    micro = report["micro avg"]
    macro = {key: float(np.mean([metrics[key] for metrics in per_entity.values()]))
             for key in fields[:3]}
    return {"precision": float(micro["precision"]), "recall": float(micro["recall"]),
            "f1": float(micro["f1-score"]), "macro_precision": macro["precision"],
            "macro_recall": macro["recall"], "macro_f1": macro["f1-score"],
            "accuracy": (correct / total) if total else 0.0,
            "per_entity": per_entity}


@torch.no_grad()
def evaluate(model, loader, id2tag, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        size = int(batch["attention_mask"].sum(dim=1).max())
        outputs = model(input_ids=batch["input_ids"][:, :size].to(device),
                        attention_mask=batch["attention_mask"][:, :size].to(device))
        all_preds.extend(outputs.logits.argmax(-1).cpu().numpy())
        all_labels.extend(batch["labels"][:, :size].numpy())
    return compute_metrics(all_preds, all_labels, id2tag)


# ----------------------------------------------------------------------------
# Model / parameter helpers
# ----------------------------------------------------------------------------
def build_model(model_key, tag2id, id2tag, device):
    return build_token_classification_model(
        model_key, len(tag2id), id2tag, tag2id).to(device)


def clone_state(model):
    return OrderedDict((k, v.detach().cpu().clone())
                       for k, v in model.state_dict().items())


def training_loss(model, batch, device, trim_padding=False):
    # A sentence's loss depends solely on its own words. Batch-wide token
    # averaging would let one record's length change every clipped gradient.
    size = batch["input_ids"].shape[1]
    if trim_padding:
        size = max(1, int(batch["attention_mask"].sum(dim=1).max()))
    inputs = {key: batch[key][:, :size].to(device)
              for key in ("input_ids", "attention_mask")}
    labels = batch["labels"][:, :size].to(device)
    logits = model(**inputs).logits
    losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels,
                                                ignore_index=-100, reduction="none")
    return (losses.sum(dim=1) / (labels != -100).sum(dim=1).clamp_min(1)).mean()


def train_local(model, loader, device, epochs, optimizer=None):
    model.train()
    opt = optimizer or torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_loss, steps = 0.0, 0
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            loss = training_loss(model, batch, device, trim_padding=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += loss.item()
            steps += 1
    return total_loss / max(steps, 1)


def collate_private_ner_batch(records, empty_batch):
    return default_collate(records) if records else empty_batch


def train_local_dp(model, loader, device, args, noise_multiplier, accountant):
    from opacus import PrivacyEngine
    from opacus.utils.batch_memory_manager import BatchMemoryManager

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=2e-5)
    engine = PrivacyEngine(accountant="rdp")
    engine.accountant = accountant
    noise_generator = torch.Generator(device=device)
    noise_generator.seed()
    priv_model, priv_opt, priv_loader = engine.make_private(
        module=model, optimizer=opt, data_loader=loader,
        noise_multiplier=noise_multiplier, max_grad_norm=args.max_grad_norm,
        noise_generator=noise_generator)

    # Opacus cannot infer a mapping's tensor types when its first draw is empty.
    # NER examples have fixed-length tensor fields, so supply the empty shape up front.
    empty_batch = {key: value.new_empty((0, *value.shape))
                   for key, value in loader.dataset[0].items()}
    priv_loader.collate_fn = partial(collate_private_ner_batch, empty_batch=empty_batch)

    try:
        with BatchMemoryManager(data_loader=priv_loader, optimizer=priv_opt,
                                max_physical_batch_size=args.dp_physical_batch_size) as batches:
            for _ in range(args.local_epochs):
                for batch in batches:
                    priv_opt.zero_grad()
                    if not len(batch["labels"]):
                        # Execute an empty Poisson draw as a noise-only update.
                        for param in priv_opt.params:
                            param.grad_sample = param.new_zeros((0, *param.shape))
                            param.grad = torch.zeros_like(param)
                    else:
                        training_loss(priv_model, batch, device).backward()
                    priv_opt.step()
    finally:
        priv_opt.zero_grad()
        priv_model.to_standard_module()


# ----------------------------------------------------------------------------
# Experiment: centralized
# ----------------------------------------------------------------------------
def run_centralized(model_key, args, tag2id, id2tag, device):
    info = MODELS[model_key]
    print(f"\n{'=' * 70}\nCENTRALIZED | {info['name']}\n{'=' * 70}")
    tokenizer = load_tokenizer(model_key)
    train_sents = load_bio_file(os.path.join(DATA_DIR, "centralized_train.txt"))
    test_sents = load_bio_file(os.path.join(DATA_DIR, "centralized_test.txt"))
    test_keys = {sentence_key(sentence) for sentence in test_sents}
    train_sents = [sentence for sentence in train_sents if sentence_key(sentence) not in test_keys]
    if args.limit_train:
        train_sents = train_sents[:args.limit_train]
        test_sents = test_sents[:max(4, args.limit_train)]

    bs = args.batch_size or info["batch_size"]
    train_loader = build_loader(train_sents, tokenizer, tag2id, args.max_len,
                                bs, True)
    test_loader = build_loader(test_sents, tokenizer, tag2id, args.eval_max_len,
                               bs, False)
    model = build_model(model_key, tag2id, id2tag, device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    for epoch in range(1, args.epochs + 1):
        loss = train_local(model, tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"),
                           device, 1, optimizer=opt)
        print(f"  epoch {epoch}: loss={loss:.4f}")
    final = evaluate(model, test_loader, id2tag, device)
    save_dir = os.path.join(MODELS_DIR, "centralized", model_key, "final_model")
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    record = {
        "model_key": model_key,
        "model_name": info["name"],
        "model_id": info["model_id"],
        "params_M": round(n_params, 2),
        **result_metrics(final),
        "epochs": args.epochs, "train_records": len(train_sents),
        "test_records": len(test_sents),
    }
    _save_per_entity("centralized", model_key, final["per_entity"])
    _save_per_client("centralized", model_key, None, tag2id, id2tag, device,
                     model, tokenizer, args)
    print(f"  saved final model -> {save_dir} (micro-F1={final['f1']:.4f})")
    return record


# ----------------------------------------------------------------------------
# Experiment: federated (FedAvg and DP-FedAvg)
# ----------------------------------------------------------------------------
def run_federated(model_key, args, tag2id, id2tag, device, use_dp):
    from opacus.accountants import RDPAccountant

    info = MODELS[model_key]
    method = "dp_fedavg" if use_dp else "fedavg"
    tokenizer = load_tokenizer(model_key)
    bs = args.batch_size or info["batch_size"]
    global_test = load_bio_file(os.path.join(DATA_DIR, "global_test.txt"))
    test_keys = {sentence_key(sentence) for sentence in global_test}
    train_loaders, test_loaders = [], []
    if args.limit_train:
        global_test = global_test[:max(4, args.limit_train)]
    global_loader = build_loader(global_test, tokenizer, tag2id, args.eval_max_len, bs, False)
    for cid in range(3):
        train = load_bio_file(os.path.join(DATA_DIR, f"client_{cid}_train.txt"))
        train = [s for s in train if sentence_key(s) not in test_keys]
        test = load_bio_file(os.path.join(DATA_DIR, f"client_{cid}_test.txt"))
        if args.limit_train:
            train, test = train[:args.limit_train], test[:max(4, args.limit_train)]
        generator = torch.Generator() if use_dp else None
        if generator is not None:
            generator.seed()
        train_loaders.append(build_loader(train, tokenizer, tag2id, args.max_len,
                                          bs, True, generator))
        test_loaders.append(build_loader(test, tokenizer, tag2id, args.eval_max_len,
                                         bs, False))

    global_model = build_model(model_key, tag2id, id2tag, device)
    client_model = build_model(model_key, tag2id, id2tag, device)
    if use_dp:
        prepare_model_for_dp(client_model)
    initial_state = clone_state(global_model)
    total_train = sum(len(loader.dataset) for loader in train_loaders)
    for noise in (args.noise if use_dp else [None]):
        global_model.load_state_dict(initial_state)
        history = History()
        accountants = [RDPAccountant() for _ in train_loaders] if use_dp else []
        suffix = f"_noise{noise}" if use_dp else ""
        checkpoint = os.path.join(MODELS_DIR, method, model_key, f"resume{suffix}.pt")
        settings = (args.seed, args.rounds, args.local_epochs, args.max_len,
                    bs, args.delta, args.max_grad_norm, args.limit_train, noise)
        start = 0
        if os.path.exists(checkpoint):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["settings"] != settings:
                raise ValueError(f"Settings changed for {checkpoint}. Use a different output directory.")
            global_model.load_state_dict(saved["model"])
            history.losses_distributed = saved["losses"]
            history.metrics_distributed = saved["metrics"]
            for accountant, entries in zip(accountants, saved["accountant_entries"]):
                accountant.history = entries
            start = saved["round"]
            torch.set_rng_state(saved["cpu_rng"])
            if device == "cuda" and saved["gpu_rng"] is not None:
                torch.cuda.set_rng_state(saved["gpu_rng"])
        print(f"{method} | {info['name']} | noise={noise} | {total_train} train records "
              f"| starting after round {start}")

        for rnd in range(start + 1, args.rounds + 1):
            t0 = time.monotonic()
            aggregate = OrderedDict()
            losses = []
            for cid, loader in enumerate(train_loaders):
                client_model.load_state_dict(global_model.state_dict())
                if use_dp:
                    train_local_dp(client_model, loader, device, args, noise, accountants[cid])
                else:
                    losses.append(train_local(client_model, loader, device, args.local_epochs))
                weight = len(loader.dataset) / total_train
                for key, value in client_model.state_dict().items():
                    value = value.detach().cpu()
                    if cid == 0:
                        aggregate[key] = value * weight if value.is_floating_point() else value.clone()
                    elif value.is_floating_point():
                        aggregate[key].add_(value, alpha=weight)
                print(f"  round {rnd}/{args.rounds}, client {cid + 1}/3 complete")
            global_model.load_state_dict(aggregate)
            if use_dp:
                eps = [float(a.get_epsilon(delta=args.delta)) for a in accountants]
                history.metrics_distributed.setdefault("epsilon", []).append((rnd, max(eps)))
                history.metrics_distributed.setdefault("epsilon_by_client", []).append((rnd, eps))
                status = f"max cumulative epsilon={max(eps):.3f}"
            else:
                loss = float(np.mean(losses))
                history.losses_distributed.append((rnd, loss))
                status = f"mean client training loss={loss:.4f}"
            print(f"  round {rnd}/{args.rounds}: {status} ({time.monotonic() - t0:.0f}s)")
            os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
            torch.save({"settings": settings, "round": rnd, "model": aggregate,
                        "losses": history.losses_distributed, "metrics": history.metrics_distributed,
                        "accountant_entries": [accountant.history for accountant in accountants],
                        "cpu_rng": torch.get_rng_state(),
                        "gpu_rng": torch.cuda.get_rng_state() if device == "cuda" else None},
                       checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)

        final = evaluate(global_model, global_loader, id2tag, device)
        rows = []
        for cid, loader in enumerate(test_loaders):
            metrics = evaluate(global_model, loader, id2tag, device)
            rows.append({"client": f"client_{cid}", "n_test": len(loader.dataset),
                         **result_metrics(metrics), "f1": round(metrics["f1"], 6)})
        history.metrics_distributed["f1"] = [(args.rounds, final["f1"])]
        history.metrics_distributed["accuracy"] = [(args.rounds, final["accuracy"])]
        _save_history(history, f"{'dp' if use_dp else 'fedavg'}_{model_key}{suffix}")
        _save_per_entity(method, model_key, final["per_entity"], suffix)
        _save_per_client(method, model_key, rows, tag2id, id2tag, device,
                         global_model, tokenizer, args, suffix)
        save_dir = os.path.join(MODELS_DIR, method, model_key, f"global_model{suffix}")
        global_model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        row = {"model_key": model_key, "model": info["name"], "model_id": info["model_id"],
               **result_metrics(final), "rounds": args.rounds,
               "local_epochs": args.local_epochs, "train_records": total_train,
               "test_records": len(global_test)}
        if use_dp:
            eps = history.metrics_distributed["epsilon_by_client"][-1][1]
            row.update(noise_multiplier=noise, privacy=f"Noise multiplier {noise}",
                       epsilon=round(max(eps), 6), delta=args.delta,
                       **{f"epsilon_client_{i}": round(e, 6) for i, e in enumerate(eps)})
        print(f"  final test micro-F1={row['final_f1']:.4f}, macro-F1={row['macro_f1']:.4f}")
        yield row


def result_metrics(metrics):
    return {key: round(metrics[source], 6) for key, source in (
        ("final_f1", "f1"), ("final_precision", "precision"), ("final_recall", "recall"),
        ("macro_f1", "macro_f1"), ("macro_precision", "macro_precision"),
        ("macro_recall", "macro_recall"), ("final_accuracy", "accuracy"))}


def _save_history(history, stem):
    path = os.path.join(RESULTS_DIR, f"{stem}_history.pkl")
    with open(path, "wb") as f:
        pickle.dump(vars(history), f)
    print(f"  saved history -> {path}")


def _save_per_entity(method, model_key, per_entity, suffix=""):
    path = os.path.join(RESULTS_DIR, f"per_entity_{method}_{model_key}{suffix}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(per_entity, f, indent=2)


def _save_per_client(method, model_key, rows, tag2id, id2tag, device,
                     model, tokenizer, args, suffix=""):
    if rows is None:
        # For centralized, score each hospital's test split with the final model.
        rows = []
        for cid in range(3):
            te = load_bio_file(os.path.join(DATA_DIR, f"client_{cid}_test.txt"))
            if args.limit_train:
                te = te[:max(4, args.limit_train)]
            loader = build_loader(te, tokenizer, tag2id, args.eval_max_len,
                                  args.batch_size or 8, False)
            m = evaluate(model, loader, id2tag, device)
            rows.append({"client": f"client_{cid}", "n_test": len(te),
                         "f1": round(m["f1"], 6),
                         "precision": round(m["precision"], 6),
                         "recall": round(m["recall"], 6),
                         "accuracy": round(m["accuracy"], 6)})
    path = os.path.join(RESULTS_DIR, f"per_client_{method}_{model_key}{suffix}.csv")
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  saved per-client -> {path}")


# ----------------------------------------------------------------------------
# Result aggregation (resumable upsert)
# ----------------------------------------------------------------------------
def upsert_csv(name, rows, key_fields):
    import pandas as pd
    path = os.path.join(RESULTS_DIR, name)
    df_new = pd.DataFrame(rows)
    if os.path.exists(path):
        df_old = pd.read_csv(path)
        mask = pd.Series(False, index=df_old.index)
        for _, r in df_new.iterrows():
            cond = pd.Series(True, index=df_old.index)
            for k in key_fields:
                cond &= (df_old[k] == r[k])
            mask |= cond
        df = pd.concat([df_old[~mask], df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"  updated {path} ({len(df)} rows)")


def upsert_json(name, records, key_fields):
    path = os.path.join(RESULTS_DIR, name)
    existing = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = json.load(f)
    def ident(r):
        return tuple(r.get(k) for k in key_fields)
    keep = {ident(r) for r in records}
    merged = [r for r in existing if ident(r) not in keep] + records
    with open(path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(ALL_MODEL_KEYS))
    p.add_argument("--methods", default="centralized,fedavg,dp")
    p.add_argument("--epochs", type=int, default=5, help="centralized epochs")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--eval-max-len", type=int, default=320)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--noise", default="2.0,1.1,0.5")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--limit-train", type=int, default=0,
                   help="subsample sentences for a quick smoke test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--out-dir", default=None,
                   help="override results directory (e.g. results_smoke)")
    p.add_argument("--dp-physical-batch-size", type=int, default=4)
    p.add_argument("--require-gpu", action="store_true")
    args = p.parse_args()
    if not args.out_dir:
        p.error("--out-dir is required to keep the strict protocol separate from earlier results")
    return args


def main():
    global RESULTS_DIR, MODELS_DIR
    args = parse_args()
    if args.out_dir:
        RESULTS_DIR = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(BASE_DIR, args.out_dir)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        MODELS_DIR = os.path.join(RESULTS_DIR, "checkpoints")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu:
        if device != "cuda":
            raise RuntimeError("GPU requested but unavailable")
        torch.ones(1, device=device).sum().item()
    args.noise = [float(x) for x in args.noise.split(",")]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    print(f"Device: {device} | models: {models} | methods: {methods}")

    with open(os.path.join(DATA_DIR, "tag2id.json"), encoding="utf-8") as f:
        tag2id = json.load(f)
    with open(os.path.join(DATA_DIR, "id2tag.json"), encoding="utf-8") as f:
        id2tag = {int(k): v for k, v in json.load(f).items()}

    if args.max_len is None:
        args.max_len = MODELS[models[0]]["max_length"]

    for model_key in models:
        if model_key not in MODELS:
            print(f"  !! unknown model key '{model_key}', skipping")
            continue

        torch.manual_seed(args.seed)
        if "centralized" in methods and not already_complete("centralized_results_single_dataset.csv", model_key, args):
            rec = run_centralized(model_key, args, tag2id, id2tag, device)
            upsert_csv("centralized_results_single_dataset.csv", [rec], ["model_key"])
            upsert_json("centralized_results_single_dataset.json", [rec], ["model_key"])

        if "fedavg" in methods and not already_complete("comparison_fedavg_single_dataset.csv", model_key, args):
            for row in run_federated(model_key, args, tag2id, id2tag, device, use_dp=False):
                upsert_csv("comparison_fedavg_single_dataset.csv", [row], ["model_key"])

        if "dp" in methods:
            for row in run_federated(model_key, args, tag2id, id2tag, device, use_dp=True):
                upsert_csv("comparison_dp_single_dataset.csv", [row], ["model_key", "noise_multiplier"])

    print("\nDone.")


def already_complete(filename, model_key, args):
    if not args.skip_existing:
        return False
    import csv

    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8", newline="") as results:
        return any(row["model_key"] == model_key for row in csv.DictReader(results))


if __name__ == "__main__":
    main()
