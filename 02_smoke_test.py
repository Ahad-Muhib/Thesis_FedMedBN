#!/usr/bin/env python3
"""
FedMed-BN: CPU smoke test for the training stack.

Validates, on the SINGLE dataset (medical_entity_dataset v2) that
01_preprocess_data.py produced, that every piece the notebooks rely on
actually works before committing to a long GPU run:

    Phase A  per-model: tokenizer load, BIO->subword label alignment,
            token-classification head build, forward + backward pass
    Phase B  FedAvg    : 1 round, 3 Flower clients (real start_simulation)
    Phase C  DP-FedAvg : 1 round, Opacus PrivacyEngine, one privacy budget

All 4 models are exercised: mT5, BanglaBERT, Bangla-BERT-Base, mBERT.

Usage:
    python 02_smoke_test.py                 # phases A, B, C
    python 02_smoke_test.py --phases A
    python 02_smoke_test.py --models mbert
    python 02_smoke_test.py --sentences 8   # tiny subset per client
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import (  # noqa: E402
    ALL_MODEL_KEYS,
    DATA_DIR,
    MODELS,
    build_token_classification_model,
    load_tokenizer,
    prepare_model_for_dp,
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Number of sentences per client used by the smoke test. Kept tiny so the
# CPU-only run finishes in minutes instead of hours.
DEFAULT_SUBSET = 8


# ============================================================
# Data helpers (identical logic to notebooks 02 / 03)
# ============================================================
def load_bio_file(filepath):
    sentences = []
    current = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    current.append((parts[0], parts[1]))
    if current:
        sentences.append(current)
    return sentences


def tokenize_and_align_labels(sentences, tokenizer, tag2id, max_length=128):
    tokenized_inputs = {"input_ids": [], "attention_mask": [], "labels": []}
    for sentence in sentences:
        tokens, tags = zip(*sentence)
        encoding = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )
        word_ids = encoding.word_ids()
        label_ids = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(tag2id.get(tags[word_idx], tag2id["O"]))
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        tokenized_inputs["input_ids"].append(encoding["input_ids"])
        tokenized_inputs["attention_mask"].append(encoding["attention_mask"])
        tokenized_inputs["labels"].append(label_ids)
    return tokenized_inputs


class NERDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx]),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx]),
            "labels": torch.tensor(self.encodings["labels"][idx]),
        }

    def __len__(self):
        return len(self.encodings["input_ids"])


def load_label_maps():
    with open(os.path.join(DATA_DIR, "tag2id.json"), "r", encoding="utf-8") as f:
        tag2id = json.load(f)
    with open(os.path.join(DATA_DIR, "id2tag.json"), "r", encoding="utf-8") as f:
        id2tag = {int(k): v for k, v in json.load(f).items()}
    return tag2id, id2tag


def make_client_loaders(model_key, tag2id, num_clients=3, subset=None,
                       batch_size=None, seed=0):
    """Build (train_loaders, test_loaders) for the smoke test."""
    tokenizer = load_tokenizer(model_key)
    max_length = MODELS[model_key]["max_length"]
    batch_size = batch_size or MODELS[model_key]["batch_size"]

    rng = np.random.RandomState(seed)
    train_loaders, test_loaders = [], []
    for i in range(num_clients):
        train_sents = load_bio_file(
            os.path.join(DATA_DIR, f"client_{i}_train.txt"))
        test_sents = load_bio_file(
            os.path.join(DATA_DIR, f"client_{i}_test.txt"))
        if subset and subset < len(train_sents):
            idx = rng.choice(len(train_sents), subset, replace=False)
            train_sents = [train_sents[j] for j in idx]
        if subset and subset < len(test_sents):
            idx = rng.choice(len(test_sents), subset, replace=False)
            test_sents = [test_sents[j] for j in idx]

        train_enc = tokenize_and_align_labels(
            train_sents, tokenizer, tag2id, max_length)
        test_enc = tokenize_and_align_labels(
            test_sents, tokenizer, tag2id, max_length)
        train_loaders.append(DataLoader(
            NERDataset(train_enc), batch_size=batch_size, shuffle=True))
        test_loaders.append(DataLoader(
            NERDataset(test_enc), batch_size=batch_size, shuffle=False))
    return train_loaders, test_loaders, tokenizer


# ============================================================
# Phase A: per-model sanity
# ============================================================
def phase_a(model_keys, tag2id, id2tag, subset):
    from seqeval.metrics import f1_score

    report = {}
    for key in model_keys:
        info = MODELS[key]
        print("=" * 70)
        print(f"Phase A | {info['name']}  ({info['model_id']})")
        print("=" * 70)
        entry = {"model": info["name"], "model_id": info["model_id"]}
        t0 = time.time()
        try:
            train_loaders, test_loaders, tokenizer = make_client_loaders(
                key, tag2id, subset=subset)
            print(f"  tokenizer OK ({type(tokenizer).__name__})")

            model = build_token_classification_model(
                key, len(tag2id), id2tag, tag2id)
            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            entry["params_M"] = round(n_params, 2)
            print(f"  head OK, params = {n_params:.1f}M")

            model.train()
            batch = next(iter(train_loaders[0]))
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"])
            loss = float(out.loss.item())
            out.loss.backward()
            grad_norm = float(torch.sqrt(
                sum((p.grad ** 2).sum() for p in model.parameters()
                    if p.grad is not None)))
            entry["loss"] = round(loss, 4)
            entry["grad_norm"] = round(grad_norm, 4)
            entry["logits_shape"] = list(out.logits.shape)
            print(f"  forward/backward OK  loss={loss:.4f}  "
                  f"grad_norm={grad_norm:.4f}  logits={tuple(out.logits.shape)}")

            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for b in test_loaders[0]:
                    o = model(input_ids=b["input_ids"],
                              attention_mask=b["attention_mask"])
                    all_preds.extend(o.logits.argmax(-1).numpy())
                    all_labels.extend(b["labels"].numpy())
            true_preds = [[id2tag[p] for p, l in zip(pr, lb) if l != -100]
                          for pr, lb in zip(all_preds, all_labels)]
            true_labels = [[id2tag[l] for p, l in zip(pr, lb) if l != -100]
                           for pr, lb in zip(all_preds, all_labels)]
            n_tok = sum(len(x) for x in true_labels)
            entry["untrained_token_acc"] = round(
                sum(p == l for pr, lb in zip(true_preds, true_labels)
                    for p, l in zip(pr, lb)) / max(n_tok, 1), 4)
            entry["untrained_f1"] = round(
                f1_score(true_labels, true_preds), 4)
            print(f"  eval OK  untrained token-acc="
                  f"{entry['untrained_token_acc']:.4f} "
                  f"F1={entry['untrained_f1']:.4f}")
            entry["status"] = "OK"
            del model, tokenizer
        except Exception as e:
            entry["status"] = "FAIL"
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()
            print(f"  FAILED: {entry['error']}")
            print(entry["traceback"])
        entry["seconds"] = round(time.time() - t0, 1)
        report[key] = entry
        print()
    return report


# ============================================================
# Phases B / C: Flower
# ============================================================
def build_flower_clients(tag2id, id2tag, use_dp, noise_multiplier, local_epochs):
    import flwr as fl
    from seqeval.metrics import f1_score

    num_labels = len(tag2id)

    class NERClient(fl.client.NumPyClient):
        def __init__(self, client_id, train_loader, test_loader, device, model_key):
            self.client_id = client_id
            self.train_loader = train_loader
            self.test_loader = test_loader
            self.device = device
            self.model_key = model_key
            self.model = build_token_classification_model(
                model_key, num_labels, id2tag, tag2id).to(device)

        def get_parameters(self, config):
            return [v.detach().cpu().numpy()
                    for _, v in self.model.state_dict().items()]

        def set_parameters(self, parameters):
            state_dict = OrderedDict(
                (k, torch.tensor(v))
                for k, v in zip(self.model.state_dict().keys(), parameters))
            self.model.load_state_dict(state_dict, strict=True)

        def _local_fit(self, loader):
            self.model.train()
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5)
            for _ in range(local_epochs):
                for batch in loader:
                    optimizer.zero_grad()
                    outputs = self.model(
                        input_ids=batch["input_ids"].to(self.device),
                        attention_mask=batch["attention_mask"].to(self.device),
                        labels=batch["labels"].to(self.device))
                    outputs.loss.backward()
                    optimizer.step()

        def fit(self, parameters, config):
            self.set_parameters(parameters)
            self._local_fit(self.train_loader)
            return self.get_parameters(config={}), len(self.train_loader.dataset), {}

        def evaluate(self, parameters, config):
            self.set_parameters(parameters)
            self.model.eval()
            all_preds, all_labels, total_loss = [], [], 0.0
            with torch.no_grad():
                for batch in self.test_loader:
                    outputs = self.model(
                        input_ids=batch["input_ids"].to(self.device),
                        attention_mask=batch["attention_mask"].to(self.device),
                        labels=batch["labels"].to(self.device))
                    total_loss += outputs.loss.item()
                    all_preds.extend(outputs.logits.argmax(-1).cpu().numpy())
                    all_labels.extend(batch["labels"].cpu().numpy())
            true_preds = [[id2tag[p] for p, l in zip(pr, lb) if l != -100]
                          for pr, lb in zip(all_preds, all_labels)]
            true_labels = [[id2tag[l] for p, l in zip(pr, lb) if l != -100]
                           for pr, lb in zip(all_preds, all_labels)]
            n_tok = sum(len(x) for x in true_labels)
            accuracy = sum(p == l for pr, lb in zip(true_preds, true_labels)
                           for p, l in zip(pr, lb)) / max(n_tok, 1)
            return (float(total_loss / len(self.test_loader)),
                    len(self.test_loader.dataset),
                    {"accuracy": accuracy, "f1": f1_score(true_labels, true_preds)})

    class DPNERClient(NERClient):
        def __init__(self, client_id, train_loader, test_loader, device,
                     model_key, noise_multiplier=1.1, max_grad_norm=1.0,
                     target_delta=1e-5):
            super().__init__(client_id, train_loader, test_loader, device, model_key)
            self.noise_multiplier = noise_multiplier
            self.max_grad_norm = max_grad_norm
            self.target_delta = target_delta

        def fit(self, parameters, config):
            from opacus import PrivacyEngine
            self.set_parameters(parameters)
            self.model.train()
            # Without this, every DP client dies in Opacus clip_and_accumulate
            # and Flower silently evaluates the untrained initial model.
            prepare_model_for_dp(self.model)
            optimizer = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad], lr=2e-5)
            privacy_engine = PrivacyEngine()
            model, optimizer, loader = privacy_engine.make_private(
                module=self.model,
                optimizer=optimizer,
                data_loader=self.train_loader,
                noise_multiplier=self.noise_multiplier,
                max_grad_norm=self.max_grad_norm,
            )
            for _ in range(local_epochs):
                for batch in loader:
                    optimizer.zero_grad()
                    outputs = model(
                        input_ids=batch["input_ids"].to(self.device),
                        attention_mask=batch["attention_mask"].to(self.device),
                        labels=batch["labels"].to(self.device))
                    outputs.loss.backward()
                    optimizer.step()
            epsilon = privacy_engine.get_epsilon(delta=self.target_delta)
            print(f"  [DP client {self.client_id}] epsilon = {epsilon:.3f}")
            return (self.get_parameters(config={}),
                    len(self.train_loader.dataset),
                    {"epsilon": epsilon})

    return NERClient, DPNERClient


# ============================================================
# Phase D: centralized loop (mirrors notebook 02 train_one_model)
# ============================================================
def phase_d(model_keys, tag2id, id2tag, epochs):
    """One short centralized run per model, exercising what Phase A skips:
    the epoch loop, best-F1 checkpointing via save_pretrained, and seqeval's
    classification_report.
    """
    from seqeval.metrics import classification_report, f1_score

    central_train = load_bio_file(os.path.join(DATA_DIR, "centralized_train.txt"))
    central_test = load_bio_file(os.path.join(DATA_DIR, "centralized_test.txt"))
    print(f"Centralized split: train={len(central_train)} "
          f"test={len(central_test)} sentences")

    model_dir = os.path.join(BASE_DIR, "models", "smoke")
    report = {}
    for key in model_keys:
        info = MODELS[key]
        print("=" * 70)
        print(f"Phase D | centralized: {info['name']} | {epochs} epoch(s)")
        print("=" * 70)
        entry = {"model": info["name"]}
        t0 = time.time()
        try:
            tokenizer = load_tokenizer(key)
            max_length = info["max_length"]
            batch_size = info["batch_size"]
            train_enc = tokenize_and_align_labels(
                central_train, tokenizer, tag2id, max_length)
            test_enc = tokenize_and_align_labels(
                central_test, tokenizer, tag2id, max_length)
            train_loader = DataLoader(NERDataset(train_enc),
                                      batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(NERDataset(test_enc),
                                     batch_size=batch_size, shuffle=False)

            model = build_token_classification_model(
                key, len(tag2id), id2tag, tag2id)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5,
                                          weight_decay=0.01)
            save_dir = os.path.join(model_dir, key, "best_model")

            best_f1, best_report = -1.0, None
            for epoch in range(epochs):
                model.train()
                total_loss = 0.0
                for batch in train_loader:
                    optimizer.zero_grad()
                    outputs = model(input_ids=batch["input_ids"],
                                    attention_mask=batch["attention_mask"],
                                    labels=batch["labels"])
                    outputs.loss.backward()
                    optimizer.step()
                    total_loss += outputs.loss.item()

                model.eval()
                all_preds, all_labels = [], []
                with torch.no_grad():
                    for batch in test_loader:
                        outputs = model(input_ids=batch["input_ids"],
                                        attention_mask=batch["attention_mask"])
                        all_preds.extend(outputs.logits.argmax(-1).numpy())
                        all_labels.extend(batch["labels"].numpy())
                true_preds = [[id2tag[p] for p, l in zip(pr, lb) if l != -100]
                              for pr, lb in zip(all_preds, all_labels)]
                true_labels = [[id2tag[l] for p, l in zip(pr, lb) if l != -100]
                               for pr, lb in zip(all_preds, all_labels)]
                f1 = f1_score(true_labels, true_preds)
                print(f"  epoch {epoch + 1}/{epochs}: "
                      f"loss={total_loss / len(train_loader):.4f} F1={f1:.4f}")
                if f1 > best_f1:
                    best_f1 = f1
                    best_report = classification_report(true_labels, true_preds,
                                                        digits=4)
                    model.save_pretrained(save_dir)
                    tokenizer.save_pretrained(save_dir)

            entry["status"] = "OK"
            entry["best_f1"] = round(best_f1, 4)
            entry["saved_to"] = save_dir
            entry["files_written"] = sorted(os.listdir(save_dir))
            print(f"  checkpoint files: {entry['files_written']}")
            del model, tokenizer
        except Exception as e:
            entry["status"] = "FAIL"
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()
            print(f"  FAILED: {entry['error']}\n{entry['traceback']}")
        entry["seconds"] = round(time.time() - t0, 1)
        report[key] = entry
        print()
    return report


def weighted_aggregate_metrics(metrics):
    """Sample-weighted average of client metrics.

    Flower >=1.9 leaves FedAvg(evaluate_metrics_aggregation_fn=None), which
    means history.metrics_distributed stays EMPTY and any notebook reading it
    silently records F1 = 0. Without this the federated results table is all
    zeros.
    """
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {}
    keys = metrics[0][1].keys()
    return {k: float(sum(n * float(m[k]) for n, m in metrics) / total)
            for k in keys}


def run_flower(model_key, tag2id, id2tag, rounds, subset, use_dp,
               noise_multiplier, local_epochs, client_resources):
    import flwr as fl
    from flwr.simulation import start_simulation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loaders, test_loaders, _ = make_client_loaders(
        model_key, tag2id, subset=subset)
    NERClient, DPNERClient = build_flower_clients(
        tag2id, id2tag, use_dp, noise_multiplier, local_epochs)

    mode = "DP-FedAvg" if use_dp else "FedAvg"
    label = MODELS[model_key]["name"]
    extra = f" | noise_multiplier={noise_multiplier}" if use_dp else ""
    print("=" * 70)
    print(f"Phase {'C' if use_dp else 'B'} | {mode}: {label} | "
          f"{rounds} round(s) x 3 clients{extra}")
    print("=" * 70)

    def client_fn(cid: str):
        client_id = int(cid)
        if use_dp:
            return DPNERClient(client_id, train_loaders[client_id],
                               test_loaders[client_id], device, model_key,
                               noise_multiplier=noise_multiplier)
        return NERClient(client_id, train_loaders[client_id],
                         test_loaders[client_id], device, model_key)

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        evaluate_metrics_aggregation_fn=weighted_aggregate_metrics,
        fit_metrics_aggregation_fn=weighted_aggregate_metrics,
        # Surface client crashes instead of silently evaluating the untrained
        # initial model (which is what a failed DP-FedAvg round looks like).
        accept_failures=False,
    )
    t0 = time.time()
    history = start_simulation(
        client_fn=client_fn,
        num_clients=3,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
        client_resources=client_resources,
    )
    acc = history.metrics_distributed.get("accuracy", [])
    f1 = history.metrics_distributed.get("f1", [])
    loss = history.losses_distributed
    print(f"  -> OK in {time.time() - t0:.1f}s | "
          f"loss={[round(l, 4) for _, l in (loss or [])]} | "
          f"acc={[round(a, 4) for _, a in acc]} | "
          f"f1={[round(v, 4) for _, v in f1]}")
    return {
        "mode": mode,
        "rounds": rounds,
        "final_accuracy": round(acc[-1][1], 4) if acc else None,
        "final_f1": round(f1[-1][1], 4) if f1 else None,
        "seconds": round(time.time() - t0, 1),
    }


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="ABCD",
                    help="subset of A (model sanity), B (FedAvg), "
                         "C (DP-FedAvg), D (centralized loop)")
    ap.add_argument("--models", nargs="*", default=None,
                    help=f"model keys to test (default: {ALL_MODEL_KEYS})")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--sentences", type=int, default=DEFAULT_SUBSET,
                    help="sentences per client for phases B/C")
    ap.add_argument("--noise-multiplier", type=float, default=1.1)
    ap.add_argument("--central-epochs", type=int, default=1,
                    help="epochs for phase D")
    args = ap.parse_args()

    model_keys = args.models or ALL_MODEL_KEYS
    for k in model_keys:
        if k not in MODELS:
            ap.error(f"unknown model key {k!r}; choose from {ALL_MODEL_KEYS}")

    phases = args.phases.upper()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | models: {model_keys} | phases: {phases}")
    print(f"Labels present in data/: {len(load_label_maps()[0])}\n")

    # CPU box -> never ask Ray for a GPU or it will hang waiting for one.
    client_resources = {"num_gpus": 1.0 if device == "cuda" else 0.0,
                        "num_cpus": 2.0}

    tag2id, id2tag = load_label_maps()
    report = {"device": device, "subset": args.sentences,
              "phases": phases, "models": {}}

    if "A" in phases:
        report["models"] = phase_a(model_keys, tag2id, id2tag, args.sentences)

    if "D" in phases:
        phase_d_report = phase_d(model_keys, tag2id, id2tag,
                                 args.central_epochs)
        for key, entry in phase_d_report.items():
            report["models"].setdefault(key, {}).update(
                {"centralized": entry})

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if "B" in phases or "C" in phases:
        for key in model_keys:
            entry = report["models"].setdefault(key, {})
            for phase, use_dp in (("B", False), ("C", True)):
                if phase not in phases:
                    continue
                tag = "fedavg" if not use_dp else "dp"
                try:
                    entry[tag] = run_flower(
                        key, tag2id, id2tag, args.rounds, args.sentences,
                        use_dp, args.noise_multiplier, args.local_epochs,
                        client_resources)
                except Exception as e:
                    entry[tag] = {"status": "FAIL",
                                  "error": f"{type(e).__name__}: {e}"}
                    print(f"  FAILED: {entry[tag]['error']}\n"
                          f"{traceback.format_exc()}")

    out_path = os.path.join(RESULTS_DIR, "smoke_test_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("SMOKE TEST SUMMARY")
    print("=" * 70)
    for key, entry in report["models"].items():
        bits = [f"{MODELS[key]['name']:16s}"]
        if "status" in entry:
            bits.append(f"A={entry['status']}")
            if entry.get("error"):
                bits.append(entry["error"][:60])
        for tag, label in (("fedavg", "B=FedAvg"), ("dp", "C=DP-FedAvg")):
            if tag in entry:
                r = entry[tag]
                bits.append(f"{label}={'OK' if 'status' not in r else r['status']}")
        if "centralized" in entry:
            r = entry["centralized"]
            bits.append(f"D=central={r.get('status')}")
            if r.get("best_f1") is not None:
                bits.append(f"F1={r['best_f1']}")
        print("  " + " | ".join(bits))
    print(f"\nReport written to {out_path}")


if __name__ == "__main__":
    main()