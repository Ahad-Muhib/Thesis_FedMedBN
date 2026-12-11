"""Build defence tables and figures from completed strict-protocol runs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_DIR
from run_experiments import load_bio_file, sentence_key


def client_distribution():
    data = Path(DATA_DIR)
    test = load_bio_file(data / "global_test.txt")
    test_keys = {sentence_key(sentence) for sentence in test}
    rows = []
    for i in range(3):
        train = load_bio_file(data / f"client_{i}_train.txt")
        train = [sentence for sentence in train if sentence_key(sentence) not in test_keys]
        tags = Counter(tag[2:] for sentence in train for _, tag in sentence if tag.startswith("B-"))
        rows.append({"Client": f"Client {i + 1}", "Train records": len(train),
                     "Test records": len(load_bio_file(data / f"client_{i}_test.txt")), **tags})
    return pd.DataFrame(rows).set_index("Client").fillna(0).astype(int)


def save_plot(ax, path, maximum=None):
    if maximum is not None:
        ax.set_ylim(0, maximum)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(ax.figure)


def write_report(output):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    clients = client_distribution()
    clients.to_csv(output / "client_distribution.csv")
    proportions = clients.drop(columns=["Train records", "Test records"])
    proportions = proportions.div(proportions.sum(axis=1), axis=0)
    proportions.columns = [name.replace("_", " ").title() for name in proportions.columns]
    ax = proportions.plot.bar(stacked=True, figsize=(10.2, 4.1), rot=0,
                              color=["#306588", "#31a29a", "#e09947", "#a76a9c", "#97a53e", "#9c6d50"])
    ax.set(xlabel="Simulated client", ylabel="Share of BIO begin tags", title="Training entity mix by client")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.figure.tight_layout()
    ax.figure.savefig(figures / "client_label_mix.png", dpi=220, bbox_inches="tight")
    plt.close(ax.figure)

    tables = []
    for method, file in (("Dictionary", "comparison_dictionary.csv"),
                         ("Centralized", "centralized_results_single_dataset.csv"),
                         ("FedAvg", "comparison_fedavg_single_dataset.csv"),
                         ("DP-FedAvg", "comparison_dp_single_dataset.csv")):
        path = output / file
        if path.exists():
            rows = pd.read_csv(path).rename(columns={"model_name": "model"})
            tables.append(rows.assign(method=method))
    if not tables:
        print(f"Saved data distribution to {output}; awaiting completed training results.")
        return

    table = pd.concat(tables, ignore_index=True).reindex(columns=[
        "model", "method", "noise_multiplier", "epsilon", "delta", "final_precision",
        "final_recall", "final_f1", "macro_f1", "final_accuracy", "train_records", "test_records"])
    table.to_csv(output / "result_summary_table.csv", index=False)
    table = table.rename(columns={"model": "Model", "method": "Method", "noise_multiplier": "Noise",
                                  "epsilon": "Epsilon", "final_f1": "Micro F1", "macro_f1": "Macro F1"})
    table[["Model", "Method", "Noise", "Epsilon", "Micro F1", "Macro F1"]].to_latex(
        output / "result_summary_table.tex", index=False, na_rep="--", float_format="%.3f")
    baseline = table.loc[table["Method"].isin(["Centralized", "FedAvg"])]
    if not baseline.empty:
        ax = baseline.pivot(index="Model", columns="Method", values="Micro F1").plot.bar(
            rot=0, figsize=(7.6, 3.8), color=["#306588", "#31a29a"])
        ax.set(xlabel="", ylabel="Strict span micro-F1", title="Centralized and FedAvg results")
        save_plot(ax, figures / "centralized_vs_fedavg.png", maximum=1)

    privacy = table.loc[table["Method"] == "DP-FedAvg"]
    if not privacy.empty:
        _, ax = plt.subplots(figsize=(7.6, 3.8))
        for model, rows in privacy.groupby("Model"):
            rows = rows.sort_values("Epsilon")
            ax.plot(rows["Epsilon"], rows["Micro F1"], marker="o", label=model)
        ax.set(xlabel="Maximum cumulative client epsilon per fit (log scale)",
               xscale="log", ylabel="Strict span micro-F1", title="Privacy and utility")
        save_plot(ax, figures / "privacy_utility.png", maximum=max(0.02, 1.2 * privacy["Micro F1"].max()))

    entities = []
    for file in output.glob("per_entity_*.json"):
        for entity, metrics in json.loads(file.read_text(encoding="utf-8")).items():
            entities.append({"run": file.stem.removeprefix("per_entity_"), "entity": entity, **metrics})
    if entities:
        pd.DataFrame(entities).sort_values(["run", "entity"]).to_csv(output / "per_entity_summary.csv", index=False)
    per_client = []
    for file in sorted(output.glob("per_client_*.csv")):
        if file.name == "per_client_summary.csv":
            continue
        rows = pd.read_csv(file)
        for metric in ("f1", "precision", "recall", "accuracy"):
            final = f"final_{metric}"
            if final in rows:
                rows[metric] = rows.pop(final)
        per_client.append(rows.assign(run=file.stem.removeprefix("per_client_")))
    if per_client:
        pd.concat(per_client, ignore_index=True).to_csv(output / "per_client_summary.csv", index=False)
    print(f"Saved {len(table)} completed runs to {output / 'result_summary_table.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/defence"))
    write_report(parser.parse_args().out_dir)
