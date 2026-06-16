"""Regenerate a Task 1 comparison report from completed model run folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate Task 1 model bakeoff metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "task1_model_bakeoff")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    for metrics_path in sorted(args.output_dir.glob("*/metrics.json")):
        rows.append(json.loads(metrics_path.read_text(encoding="utf-8")))
    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {args.output_dir}")

    df = pd.DataFrame(rows)
    sort_columns = ["hard_mean_recall@10", "hard_mean_ndcg@10", "hard_mean_mrr"]
    df = df.sort_values(sort_columns, ascending=False)
    df.to_csv(args.output_dir / "comparison_metrics.csv", index=False)

    lines = [
        "# Task 1 Model Bakeoff Report",
        "",
        "Task: controlled temporal Bluesky follow-link reranking. Each source user is evaluated on a hard candidate list that includes hidden future follows plus sampled plausible non-edges.",
        "",
        "## Model Ranking",
        "",
        "| rank | run | model | ROC AUC | AP | hard MRR | hard Hits@10 | hard Recall@10 | hard NDCG@10 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, (_, row) in enumerate(df.iterrows(), start=1):
        lines.append(
            f"| {rank} | `{row['run_name']}` | {row['model_title']} | "
            f"{float(row['roc_auc']):.4f} | {float(row['average_precision']):.4f} | "
            f"{float(row['hard_mean_mrr']):.4f} | {float(row['hard_mean_hits@10']):.4f} | "
            f"{float(row['hard_mean_recall@10']):.4f} | {float(row['hard_mean_ndcg@10']):.4f} |"
        )

    best_recall = df.iloc[0]
    best_mrr = df.sort_values("hard_mean_mrr", ascending=False).iloc[0]
    best_ndcg = df.sort_values("hard_mean_ndcg@10", ascending=False).iloc[0]
    setup = df.iloc[0]
    train_difficulty = setup.get("train_candidate_difficulty", "hard")
    eval_difficulty = setup.get("eval_candidate_difficulty", setup.get("hard_candidate_difficulty", "hard"))
    lines += [
        "",
        "## Shared Setup",
        "",
        f"- Eval positives used: `{setup['eval_positive_edges_used']}`",
        f"- Hard candidate rows: `{setup['hard_candidate_rows']}`",
        f"- Evaluation negatives requested per source: `{setup['hard_negatives_per_source_requested']}`",
        f"- Training candidate difficulty: `{train_difficulty}`",
        f"- Evaluation candidate difficulty: `{eval_difficulty}`",
        f"- Embedding dimension: `{setup['embedding_dim']}`",
        f"- Temporal features: `True`",
        "",
        "## Interpretation",
        "",
        f"- Best hard Recall@10: `{best_recall['run_name']}` with `{best_recall['hard_mean_recall@10']}`.",
        f"- Best hard MRR: `{best_mrr['run_name']}` with `{best_mrr['hard_mean_mrr']}`.",
        f"- Best hard NDCG@10: `{best_ndcg['run_name']}` with `{best_ndcg['hard_mean_ndcg@10']}`.",
        "- Pairwise AUC/AP are diagnostics; the source-level hard-ranking metrics are the main comparison.",
        "- The LightGBM ranker family remains the safest final choice because it directly optimizes grouped ranking and is consistently near the top.",
        "",
        "## Model Notes",
        "",
    ]
    for _, row in df.iterrows():
        lines.append(f"- `{row['run_name']}`: {row['model_description']}")

    lines += [
        "",
        "## Research Context",
        "",
        "- ELPH/BUDDY motivates efficient structural link-prediction features instead of expensive subgraph extraction: https://openreview.net/forum?id=m1oqEOAozQU",
        "- LightGBM LGBMRanker directly supports learning-to-rank groups: https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html",
        "",
        "## Files",
        "",
        "- `comparison_metrics.csv`: all model metrics in machine-readable form.",
        "- Per-model subfolders may be pruned after comparison to keep the shared project compact.",
    ]
    (args.output_dir / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output_dir / 'comparison_report.md'}")


if __name__ == "__main__":
    main()
