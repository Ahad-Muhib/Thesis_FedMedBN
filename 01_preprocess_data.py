#!/usr/bin/env python3
"""
FedMed-BN: Data preprocessing -- SINGLE centralized dataset

Reads ONLY:
    downloaded datasets/medical_entity_dataset v2.xlsx

and produces every downstream file (all derived from that one dataset):
    data/unified_bio.txt                 full dataset in CoNLL BIO format
    data/tag2id.json, data/id2tag.json   label vocabulary
    data/centralized_train.txt           combined train (centralized baseline)
    data/centralized_test.txt
    data/client_{0,1,2}_{train,test}.txt non-IID partitions for 3 hospitals

Fixes vs the old 3-dataset pipeline:
  * "Medicine\\ Chemical Name" is now mapped to MEDICINE (previously fell
    through to 'O', silently deleting every medicine entity).
  * comma-separated multi-entities (e.g. "pain, fever") are split and each
    sub-entity is labeled independently.
  * all occurrences of an entity in a sentence are labeled (not only the first).
  * light suffix/affix normalization matches inflected Bangla forms, e.g.
    "theke/er/k's" -> "thak" -- so "medicine-er" tags "medicine", etc.
    (this recovers ~13% more entities than exact matching alone).
  * tag2id.json / id2tag.json are generated here so every training notebook
    shares the same label vocabulary.
"""

import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import (
    DATA_DIR,
    DATASET_PATH,
    TEXT_COL,
    ENTITY_COL,
    LABEL_COL,
    LABEL_MAPPING,
)

# Word-level tokenization: keep Bangla/English letters and digits together,
# drop punctuation (danda, commas, brackets, slashes) as standalone tokens.
TOKEN_RE = re.compile(r"[\u0980-\u09FF0-9A-Za-z]+")

ENTITY_SPLIT_RE = re.compile(r"[,;|]")

# Common Bangla nominal affixes, longest-first, used ONLY for span matching.
# The base form must keep >= 2 chars, and matches are only accepted against
# medical entity tokens, so false positives are rare.
AFFIXES = [
    "গুলোতে", "গুলোর", "গুলির", "গুলো", "খানির", "খানিটির",
    "টির", "টিতে", "টের", "দের", "েরটা", "খানি", "খানা",
    "ের", "রে", "েতে", "এতে", "য়",
    "কে", "তে", "এ", "ই", "টা", "টি",
]


def base_form(token):
    """Strip trailing Bangla case/plural affixes to the base word."""
    for affix in AFFIXES:
        if token.endswith(affix) and len(token) - len(affix) >= 2:
            return token[: -len(affix)]
    return token


# ============================================================
# Loading
# ============================================================
def load_dataset(path=None):
    path = path or DATASET_PATH
    df = pd.read_excel(path)
    print(f"Dataset: {os.path.basename(path)}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("Label distribution:")
    for label, count in df[LABEL_COL].value_counts().items():
        print(f"  {label} -> {LABEL_MAPPING.get(label, 'UNMAPPED')} : {count}")
    return df


# ============================================================
# BIO conversion
# ============================================================
def tokenize_words(text):
    return TOKEN_RE.findall(text)


def convert_to_bio(df):
    """Convert entity-level annotations to sentence-level BIO.

    - one sentence per unique Text value
    - split comma-separated entity cells into individual entities
    - label every non-overlapping occurrence of each entity
    - first annotation wins if spans ever overlap
    """
    sentences = []
    df = df.dropna(subset=[ENTITY_COL, TEXT_COL])

    total_entities = 0
    matched_entities = 0

    for text, group in df.groupby(TEXT_COL):
        tokens = tokenize_words(str(text))
        if not tokens:
            continue

        # Affix-stripped forms used only for span matching (same length).
        base_tokens = [base_form(t) for t in tokens]

        labels = ["O"] * len(tokens)

        for _, row in group.iterrows():
            entity_type = LABEL_MAPPING.get(str(row[LABEL_COL]).strip())
            if entity_type is None:
                continue

            for raw_entity in ENTITY_SPLIT_RE.split(str(row[ENTITY_COL])):
                entity_tokens = [base_form(t)
                                 for t in tokenize_words(raw_entity.strip())]
                if not entity_tokens:
                    continue

                total_entities += 1
                n = len(entity_tokens)
                found = False
                i = 0
                while i <= len(base_tokens) - n:
                    if tuple(base_tokens[i:i + n]) == tuple(entity_tokens):
                        for j in range(n):
                            if labels[i + j] == "O":
                                labels[i + j] = ("B-" if j == 0 else "I-") + entity_type
                        i += n  # non-overlapping
                        found = True
                    else:
                        i += 1
                if found:
                    matched_entities += 1

        sentences.append(list(zip(tokens, labels)))

    print(f"Sentences: {len(sentences)}")
    print(f"Entities matched: {matched_entities}/{total_entities}")
    return sentences


# ============================================================
# Tag unification (defensive - output is already canonical)
# ============================================================
def normalize_tags(sentences):
    """Map legacy/alternate tag naming to canonical MEDICINE/DISEASE/... set.
    Canonical B-/I- tags pass through unchanged (default = same tag, not 'O')."""
    tag_aliases = {
        # Canonical identity entries
        "O": "O",
        "B-MEDICINE": "B-MEDICINE", "I-MEDICINE": "I-MEDICINE",
        "B-DISEASE": "B-DISEASE", "I-DISEASE": "I-DISEASE",
        "B-ORGAN": "B-ORGAN", "I-ORGAN": "I-ORGAN",
        "B-HORMONE": "B-HORMONE", "I-HORMONE": "I-HORMONE",
        "B-PHARMACOLOGICAL_CLASS": "B-PHARMACOLOGICAL_CLASS",
        "I-PHARMACOLOGICAL_CLASS": "I-PHARMACOLOGICAL_CLASS",
        "B-COMMON_MEDICAL_TERMS": "B-COMMON_MEDICAL_TERMS",
        "I-COMMON_MEDICAL_TERMS": "I-COMMON_MEDICAL_TERMS",
        # Legacy names from the original raw xlsx labels
        "B-Medicine": "B-MEDICINE", "I-Medicine": "I-MEDICINE",
        "B-Disease": "B-DISEASE", "I-Disease": "I-DISEASE",
        "B-Organ": "B-ORGAN", "I-Organ": "I-ORGAN",
        "B-Hormone": "B-HORMONE", "I-Hormone": "I-HORMONE",
        "B-Common Medical Terms": "B-COMMON_MEDICAL_TERMS",
        "I-Common Medical Terms": "I-COMMON_MEDICAL_TERMS",
        "B-Pharmacological Class": "B-PHARMACOLOGICAL_CLASS",
        "I-Pharmacological Class": "I-PHARMACOLOGICAL_CLASS",
    }
    unified = []
    for sent in sentences:
        unified.append([(tok, tag_aliases.get(tag, tag)) for tok, tag in sent])
    return unified


# ============================================================
# Label vocabulary
# ============================================================
def build_tag_vocab(sentences):
    """Deterministic vocab: O, then sorted B-*, then sorted I-*."""
    tags = {tag for sent in sentences for _, tag in sent}
    tag_list = ["O"]
    tag_list.extend(sorted(t for t in tags if t.startswith("B-")))
    tag_list.extend(sorted(t for t in tags if t.startswith("I-")))
    tag2id = {tag: i for i, tag in enumerate(tag_list)}
    id2tag = {i: tag for tag, i in tag2id.items()}
    return tag2id, id2tag


# ============================================================
# IO / partitioning
# ============================================================
def save_bio_format(sentences, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for sent in sentences:
            for token, tag in sent:
                f.write(f"{token} {tag}\n")
            f.write("\n")
    print(f"Saved {len(sentences)} sentences -> {output_path}")


def sentence_category(sent):
    """Dominant entity category of a sentence (used for non-IID skew)."""
    tags = [t for _, t in sent if t != "O"]
    if not tags:
        return "other"
    disease = sum("DISEASE" in t or "SYMPTOM" in t for t in tags)
    medicine = sum("MEDICINE" in t or "PHARMACOLOGICAL" in t for t in tags)
    organ = sum("ORGAN" in t or "ANATOMY" in t for t in tags)
    if disease and disease >= medicine and disease >= organ:
        return "disease"
    if medicine and medicine >= organ:
        return "medicine"
    if organ:
        return "organ"
    return "other"


# Each ROW is one client's share of one category and every row sums to 1.0,
# so EVERY sentence is assigned to exactly one client (no data is discarded and
# no sentence is duplicated), while the per-hospital label mix stays skewed.
CLIENT_CATEGORY_WEIGHTS = {
    "disease":  [0.60, 0.20, 0.20],  # Hospital A: diagnostic centre
    "medicine": [0.20, 0.60, 0.20],  # Hospital B: pharmacy / prescription clinic
    "organ":    [0.20, 0.20, 0.60],  # Hospital C: surgical / organ speciality
    "other":    [0.34, 0.33, 0.33],  # generic sentences spread evenly
}


def create_non_iid_partitions(sentences, num_clients=3, seed=42):
    """Non-IID partitions that use the FULL corpus (each sentence exactly once).

    Previous version kept only ~30% of the corpus because it drew a fraction of
    each topic pool per client instead of partitioning the pool. Here each topic
    pool is split proportionally across the clients, so the union of all client
    silos == the whole dataset.
    """
    rng = np.random.RandomState(seed)
    pools = {"disease": [], "medicine": [], "organ": [], "other": []}
    for sent in sentences:
        pools[sentence_category(sent)].append(sent)

    print("Pools  -> " + ", ".join(f"{k}: {len(v)}" for k, v in pools.items()))

    client_data = [[] for _ in range(num_clients)]
    for category, pool in pools.items():
        order = rng.permutation(len(pool))
        pool = [pool[i] for i in order]
        weights = CLIENT_CATEGORY_WEIGHTS[category]
        counts = [int(round(w * len(pool))) for w in weights]
        counts[-1] = len(pool) - sum(counts[:-1])  # fix rounding drift
        start = 0
        for client_idx, n in enumerate(counts):
            client_data[client_idx].extend(pool[start:start + n])
            start += n

    for client_idx in range(num_clients):
        rng.shuffle(client_data[client_idx])
        print(f"Client {client_idx}: {len(client_data[client_idx])} sentences")

    total = sum(len(c) for c in client_data)
    assert total == len(sentences), (total, len(sentences))
    return client_data


def split_train_test(client_data, test_ratio=0.2):
    train_data, test_data = [], []
    for client_sentences in client_data:
        train, test = train_test_split(
            client_sentences, test_size=test_ratio, random_state=42)
        train_data.append(train)
        test_data.append(test)
    return train_data, test_data


# ============================================================
# Main
# ============================================================
def main():
    df = load_dataset()

    sentences_raw = convert_to_bio(df)
    sentences = normalize_tags(sentences_raw)
    print(f"\nTotal sentences: {len(sentences)}")

    # Full unified dataset + label vocabulary
    save_bio_format(sentences, os.path.join(DATA_DIR, "unified_bio.txt"))

    tag2id, id2tag = build_tag_vocab(sentences)
    with open(os.path.join(DATA_DIR, "tag2id.json"), "w", encoding="utf-8") as f:
        json.dump(tag2id, f, indent=2)
    with open(os.path.join(DATA_DIR, "id2tag.json"), "w", encoding="utf-8") as f:
        json.dump(id2tag, f, indent=2)

    print("\nLabel vocabulary:")
    for tag, idx in tag2id.items():
        print(f"  {idx}: {tag}")

    # Non-IID partitions for FL
    client_data = create_non_iid_partitions(sentences, num_clients=3)

    # Train/test split
    train_data, test_data = split_train_test(client_data)

    # Save per-client files
    for i in range(3):
        save_bio_format(train_data[i], os.path.join(DATA_DIR, f"client_{i}_train.txt"))
        save_bio_format(test_data[i], os.path.join(DATA_DIR, f"client_{i}_test.txt"))

    # Centralized train/test for baseline
    all_train = [s for client in train_data for s in client]
    all_test = [s for client in test_data for s in client]
    save_bio_format(all_train, os.path.join(DATA_DIR, "centralized_train.txt"))
    save_bio_format(all_test, os.path.join(DATA_DIR, "centralized_test.txt"))

    # A single shared hold-out used to score the final federated global model,
    # so centralized and federated headline numbers are measured on the SAME
    # sentences (the union of the per-client test splits).
    save_bio_format(all_train, os.path.join(DATA_DIR, "global_train.txt"))
    save_bio_format(all_test, os.path.join(DATA_DIR, "global_test.txt"))

    used = len(all_train) + len(all_test)
    print(f"\nCoverage: {used}/{len(sentences)} sentences used "
          f"({100.0 * used / len(sentences):.1f}%)")
    print(f"Centralized: {len(all_train)} train / {len(all_test)} test")

    print("\nPreprocessing complete (single dataset)!")
    print("Files created in data/:")


if __name__ == "__main__":
    main()