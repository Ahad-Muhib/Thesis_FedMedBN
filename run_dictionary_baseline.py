"""Evaluate a training-only entity dictionary on the shared defence holdout."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from seqeval.scheme import Entities, IOB2

from config import DATA_DIR
from run_experiments import compute_metrics, load_bio_file, sentence_key


def predict(tokens, dictionary, lengths):
    labels = ["O"] * len(tokens)
    start = 0
    while start < len(tokens):
        for size in lengths:
            entity = dictionary.get(tokens[start:start + size]) if start + size <= len(tokens) else None
            if entity:
                labels[start:start + size] = [f"B-{entity}"] + [f"I-{entity}"] * (size - 1)
                start += size
                break
        else:
            start += 1
    return labels


def run(output):
    data = Path(DATA_DIR)
    test = load_bio_file(data / "global_test.txt")
    holdout = {sentence_key(sentence) for sentence in test}
    train = [s for s in load_bio_file(data / "global_train.txt") if sentence_key(s) not in holdout]
    labels = [[tag for _, tag in sentence] for sentence in train]
    counts = defaultdict(Counter)
    for sentence, entities in zip(train, Entities(labels, scheme=IOB2).entities):
        words = sentence_key(sentence)
        for entity in entities:
            counts[words[entity.start:entity.end]][entity.tag] += 1
    dictionary = {tokens: min(counter, key=lambda tag: (-counter[tag], tag))
                  for tokens, counter in counts.items()}
    lengths = sorted({len(tokens) for tokens in dictionary}, reverse=True)
    tag2id = json.loads((data / "tag2id.json").read_text(encoding="utf-8"))
    id2tag = {value: key for key, value in tag2id.items()}
    preds = [[tag2id[tag] for tag in predict(sentence_key(s), dictionary, lengths)] for s in test]
    labels = [[tag2id[tag] for _, tag in s] for s in test]
    metrics = compute_metrics(preds, labels, id2tag)
    row = {"model": "Exact dictionary", "method": "Dictionary", "final_f1": metrics["f1"],
           "macro_f1": metrics["macro_f1"], "final_precision": metrics["precision"],
           "final_recall": metrics["recall"], "final_accuracy": metrics["accuracy"],
           "train_records": len(train), "test_records": len(test), "dictionary_entries": len(dictionary)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison_dictionary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    (output / "per_entity_dictionary.json").write_text(json.dumps(metrics["per_entity"], indent=2),
                                                      encoding="utf-8")
    print(f"Dictionary with {len(dictionary)} entries: strict micro-F1 {metrics['f1']:.4f}, "
          f"macro-F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/defence"))
    run(parser.parse_args().out_dir)
