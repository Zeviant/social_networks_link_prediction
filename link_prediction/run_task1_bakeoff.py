"""
Run an organized Task 1 model bakeoff for BlueTempNet temporal follow prediction.

The runner builds the common temporal train/eval split once, reuses the same
pairwise and hard-ranking evaluation candidates, then trains each model spec in
link_prediction/task1_models/.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import temporal_follow_prediction as tfp
from task1_models._spec import ModelSpec


SPEC_MODULES = [
    "structural_heuristic",
    "extra_trees",
    "hist_gradient_boosting",
    "pairwise_logistic_ranker",
    "mlp_reranker",
    "lightgbm_ranker",
    "lightgbm_source_normalized",
    "lightgbm_more_hard_negatives",
    "lightgbm_conservative",
    "lightgbm_conservative_source_normalized",
]


def log(message: str) -> None:
    print(time.strftime("[%H:%M:%S]"), message, flush=True)


def parse_int_list(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def load_specs(only: set[str] | None) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    for module_name in SPEC_MODULES:
        module = importlib.import_module(f"task1_models.{module_name}")
        spec = module.SPEC
        if only is None or spec.name in only or module_name in only:
            specs.append(spec)
    if not specs:
        raise ValueError(f"No model specs matched --only={only}")
    return specs


def make_summary_args(args: argparse.Namespace, spec: ModelSpec, output_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        output_dir=output_dir,
        train_cutoff=args.train_cutoff,
        train_start=args.train_start,
        train_end=args.train_end,
        eval_cutoff=args.eval_cutoff,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        negative_ratio=1.0,
        negative_strategy="twohop",
        train_mode="ranking",
        train_ranking_negatives_per_source=spec.train_ranking_negatives_per_source,
        train_candidate_difficulty=args.train_candidate_difficulty,
        eval_candidate_difficulty=args.eval_candidate_difficulty,
        max_train_pos=args.max_train_pos,
        max_eval_pos=args.max_eval_pos,
        embedding_dim=args.embedding_dim,
        model=spec.model,
        temporal_features=True,
        source_normalized_features=spec.source_normalized,
        pairwise_rank_negatives_per_positive=spec.pairwise_rank_negatives_per_positive,
        lgbm_estimators=spec.lgbm_estimators,
        lgbm_learning_rate=spec.lgbm_learning_rate,
        lgbm_num_leaves=spec.lgbm_num_leaves,
        lgbm_min_child_samples=spec.lgbm_min_child_samples,
        lgbm_reg_lambda=spec.lgbm_reg_lambda,
        lgbm_subsample=spec.lgbm_subsample,
        lgbm_colsample_bytree=spec.lgbm_colsample_bytree,
        ranking_negatives_per_source=args.hard_negatives_per_source,
        seed=args.seed,
    )


def build_bucket_metrics(eval_y: np.ndarray, eval_types: np.ndarray, eval_score: np.ndarray) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for negative_type in sorted(set(eval_types) - {"positive"}):
        mask = (eval_y == 1) | (eval_types == negative_type)
        rows.append(
            {
                "negative_type": negative_type,
                "positive_count": int((eval_y[mask] == 1).sum()),
                "negative_count": int((eval_types == negative_type).sum()),
                "roc_auc": round(float(roc_auc_score(eval_y[mask], eval_score[mask])), 6),
                "average_precision": round(float(average_precision_score(eval_y[mask], eval_score[mask])), 6),
            }
        )
    return rows


def run_spec(
    args: argparse.Namespace,
    spec: ModelSpec,
    X_train_base: pd.DataFrame,
    train_y: np.ndarray,
    train_sources: list[str],
    train_example_types: list[str],
    X_eval_base: pd.DataFrame,
    eval_pairs: list[tuple[str, str]],
    eval_y: np.ndarray,
    eval_types: np.ndarray,
    eval_sources: list[str],
    X_hard_base: pd.DataFrame,
    hard_pairs: list[tuple[str, str]],
    hard_y: np.ndarray,
    hard_types: list[str],
    output_dir: Path,
    train_positive_edges_available: int,
    eval_positive_edges_available: int,
) -> dict[str, float | int | str]:
    spec_dir = output_dir / spec.name
    spec_dir.mkdir(parents=True, exist_ok=True)

    X_train = X_train_base
    X_eval = X_eval_base
    X_hard = X_hard_base
    if spec.source_normalized:
        log(f"Adding source-normalized features for {spec.name}")
        X_train = tfp.add_source_normalized_features(X_train_base, train_sources)
        X_eval = tfp.add_source_normalized_features(X_eval_base, eval_sources)
        X_hard = tfp.add_source_normalized_features(X_hard_base, [u for u, _ in hard_pairs])

    log(f"Training {spec.name}: {spec.description}")
    model = tfp.train_model(
        spec.model,
        X_train,
        train_y,
        args.seed,
        sources=train_sources,
        pairwise_rank_negatives_per_positive=spec.pairwise_rank_negatives_per_positive,
        lgbm_estimators=spec.lgbm_estimators,
        lgbm_learning_rate=spec.lgbm_learning_rate,
        lgbm_num_leaves=spec.lgbm_num_leaves,
        lgbm_min_child_samples=spec.lgbm_min_child_samples,
        lgbm_reg_lambda=spec.lgbm_reg_lambda,
        lgbm_subsample=spec.lgbm_subsample,
        lgbm_colsample_bytree=spec.lgbm_colsample_bytree,
    )

    eval_score = tfp.model_scores(model, X_eval)
    hard_score = tfp.model_scores(model, X_hard)
    bucket_metrics = build_bucket_metrics(eval_y, eval_types, eval_score)

    predictions = pd.DataFrame(
        {
            "source": [u for u, _ in eval_pairs],
            "target": [v for _, v in eval_pairs],
            "label": eval_y,
            "example_type": eval_types,
            "score": eval_score,
            "rank_score": tfp.rank01(eval_score),
        }
    )
    ranking_summary, ranking_by_source = tfp.source_ranking_metrics(predictions)

    hard_predictions = pd.DataFrame(
        {
            "source": [u for u, _ in hard_pairs],
            "target": [v for _, v in hard_pairs],
            "label": hard_y,
            "example_type": hard_types,
            "score": hard_score,
            "rank_score": tfp.rank01(hard_score),
        }
    )
    hard_ranking_summary, hard_ranking_by_source = tfp.source_ranking_metrics(hard_predictions)
    hard_ranking_summary = {f"hard_{key}": value for key, value in hard_ranking_summary.items()}
    hard_ranking_summary["hard_candidate_rows"] = int(len(hard_predictions))
    hard_ranking_summary["hard_negatives_per_source_requested"] = int(args.hard_negatives_per_source)
    hard_ranking_summary["hard_candidate_difficulty"] = args.eval_candidate_difficulty

    metrics: dict[str, float | int | str] = {
        "run_name": spec.name,
        "model_title": spec.title,
        "model_description": spec.description,
        "model": spec.model,
        "train_mode": "ranking",
        "negative_ratio": 1.0,
        "negative_strategy": "twohop",
        "train_ranking_negatives_per_source": spec.train_ranking_negatives_per_source,
        "train_candidate_difficulty": args.train_candidate_difficulty,
        "eval_candidate_difficulty": args.eval_candidate_difficulty,
        "temporal_features": True,
        "source_normalized_features": bool(spec.source_normalized),
        "pairwise_rank_negatives_per_positive": spec.pairwise_rank_negatives_per_positive if spec.model == "pairlogit" else 0,
        "lgbm_estimators": spec.lgbm_estimators if spec.model == "lgbm_ranker" else 0,
        "lgbm_learning_rate": spec.lgbm_learning_rate if spec.model == "lgbm_ranker" else 0,
        "lgbm_num_leaves": spec.lgbm_num_leaves if spec.model == "lgbm_ranker" else 0,
        "lgbm_min_child_samples": spec.lgbm_min_child_samples if spec.model == "lgbm_ranker" else 0,
        "lgbm_reg_lambda": spec.lgbm_reg_lambda if spec.model == "lgbm_ranker" else 0,
        "lgbm_subsample": spec.lgbm_subsample if spec.model == "lgbm_ranker" else 0,
        "lgbm_colsample_bytree": spec.lgbm_colsample_bytree if spec.model == "lgbm_ranker" else 0,
        "embedding_dim": args.embedding_dim,
        "train_positive_edges_available": train_positive_edges_available,
        "train_positive_edges_used": int((train_y == 1).sum()),
        "train_negative_edges_used": int((train_y == 0).sum()),
        "train_rows_used": int(len(train_y)),
        "eval_positive_edges_available": eval_positive_edges_available,
        "eval_positive_edges_used": int((eval_y == 1).sum()),
        "eval_negative_edges_used": int((eval_y == 0).sum()),
        "feature_count": int(X_train.shape[1]),
        "roc_auc": round(float(roc_auc_score(eval_y, eval_score)), 6),
        "average_precision": round(float(average_precision_score(eval_y, eval_score)), 6),
    }
    metrics.update(ranking_summary)
    metrics.update(hard_ranking_summary)

    feature_imp = tfp.feature_importance(model, list(X_train.columns))
    feature_imp.to_csv(spec_dir / "feature_importance.csv", index=False)
    pd.DataFrame(bucket_metrics).to_csv(spec_dir / "metrics_by_negative_type.csv", index=False)
    predictions.to_csv(spec_dir / "eval_predictions.csv", index=False)
    ranking_by_source.to_csv(spec_dir / "ranking_metrics_by_source.csv", index=False)
    hard_predictions.to_csv(spec_dir / "hard_ranking_predictions.csv", index=False)
    hard_ranking_by_source.to_csv(spec_dir / "hard_ranking_metrics_by_source.csv", index=False)
    (spec_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (spec_dir / "model_spec.json").write_text(json.dumps(spec.__dict__, indent=2), encoding="utf-8")
    tfp.write_summary(
        spec_dir,
        make_summary_args(args, spec, spec_dir),
        metrics,
        bucket_metrics,
        ranking_summary,
        hard_ranking_summary,
        feature_imp,
    )
    log(f"{spec.name}: hard Recall@10={metrics.get('hard_mean_recall@10')} hard MRR={metrics.get('hard_mean_mrr')}")
    return metrics


def write_comparison_report(output_dir: Path, specs: list[ModelSpec], metrics_rows: list[dict[str, float | int | str]], args: argparse.Namespace) -> None:
    df = pd.DataFrame(metrics_rows)
    sort_columns = ["hard_mean_recall@10", "hard_mean_ndcg@10", "hard_mean_mrr"]
    df = df.sort_values(sort_columns, ascending=False)
    df.to_csv(output_dir / "comparison_metrics.csv", index=False)

    table_columns = [
        "run_name",
        "model_title",
        "roc_auc",
        "average_precision",
        "hard_mean_mrr",
        "hard_mean_hits@10",
        "hard_mean_recall@10",
        "hard_mean_ndcg@10",
        "hard_candidate_rows",
        "train_rows_used",
        "feature_count",
    ]
    table = df[table_columns].copy()
    lines = [
        "# Task 1 Model Bakeoff Report",
        "",
        "Task: controlled temporal Bluesky follow-link reranking. Each source user is evaluated on a candidate list that includes hidden future follows plus sampled non-edges.",
        "",
        "## Shared Setup",
        "",
        f"- Train positives sampled: `{args.max_train_pos}`",
        f"- Eval positives sampled: `{args.max_eval_pos}`",
        f"- Embedding dimension: `{args.embedding_dim}`",
        f"- Evaluation negatives per source: `{args.hard_negatives_per_source}`",
        f"- Training candidate difficulty: `{args.train_candidate_difficulty}`",
        f"- Evaluation candidate difficulty: `{args.eval_candidate_difficulty}`",
        f"- Temporal features: `True`",
        f"- Pairwise diagnostic negatives: `twohop`",
        "",
        "## Model Ranking",
        "",
        "| rank | run | model | ROC AUC | AP | hard MRR | hard Hits@10 | hard Recall@10 | hard NDCG@10 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, (_, row) in enumerate(table.iterrows(), start=1):
        lines.append(
            f"| {rank} | `{row['run_name']}` | {row['model_title']} | "
            f"{float(row['roc_auc']):.4f} | {float(row['average_precision']):.4f} | "
            f"{float(row['hard_mean_mrr']):.4f} | {float(row['hard_mean_hits@10']):.4f} | "
            f"{float(row['hard_mean_recall@10']):.4f} | {float(row['hard_mean_ndcg@10']):.4f} |"
        )

    best = df.iloc[0]
    lines += [
        "",
        "## Interpretation",
        "",
        f"- Best run by hard Recall@10: `{best['run_name']}` with `{best['hard_mean_recall@10']}`.",
        "- The main metric is the hard source-level ranking block, not pairwise AUC/AP.",
        "- Pairwise AUC/AP remain useful diagnostics, but they can disagree with ranking quality.",
        "- Structural/common-neighbor baselines are included because recent link-prediction work emphasizes pairwise structural signals over plain node-classification-style GNNs.",
        "",
        "## Model Notes",
        "",
    ]
    spec_by_name = {spec.name: spec for spec in specs}
    for _, row in df.iterrows():
        spec = spec_by_name[str(row["run_name"])]
        lines.append(f"- `{spec.name}`: {spec.description}")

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
    (output_dir / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task 1 controlled temporal link-prediction model bakeoff.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--processed-dir", type=Path, default=Path("processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "task1_model_bakeoff")
    parser.add_argument("--train-cutoff", default="2024-04-01T00:00:00.000Z")
    parser.add_argument("--train-start", default="2024-04-01T00:00:00.000Z")
    parser.add_argument("--train-end", default="2024-05-01T00:00:00.000Z")
    parser.add_argument("--eval-cutoff", default="2024-05-01T00:00:00.000Z")
    parser.add_argument("--eval-start", default="2024-05-01T00:00:00.000Z")
    parser.add_argument("--eval-end", default="2024-05-12T00:00:00.000Z")
    parser.add_argument("--max-train-pos", type=int, default=3_000)
    parser.add_argument("--max-eval-pos", type=int, default=1_500)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument("--hard-negatives-per-source", type=int, default=50)
    parser.add_argument(
        "--train-candidate-difficulty",
        choices=["baseline", "easy", "hard"],
        default="hard",
        help="Candidate difficulty for source-level ranking training candidates.",
    )
    parser.add_argument(
        "--eval-candidate-difficulty",
        choices=["baseline", "easy", "hard"],
        default="hard",
        help="Candidate difficulty for the shared source-level ranking evaluation list.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", default="", help="Comma-separated run names or module names to execute.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = load_specs(parse_int_list(args.only))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)

    log(f"Running {len(specs)} model specs into {args.output_dir}")
    member_csv, community_csv = tfp.ensure_edge_caches(args.data_dir, args.processed_dir)
    user_meta = tfp.read_user_metadata(args.data_dir)
    feed_likes = tfp.read_feed_like_counts(args.data_dir)
    user_edges = tfp.load_user_edges(member_csv)
    community_edges = tfp.load_community_edges(community_csv)

    train_graph = tfp.build_snapshot(user_edges, args.train_cutoff, args.embedding_dim, args.seed, temporal_features=True)
    eval_graph = tfp.build_snapshot(user_edges, args.eval_cutoff, args.embedding_dim, args.seed + 1, temporal_features=True)
    train_feeds = tfp.build_feed_snapshot(community_edges, args.train_cutoff, feed_likes)
    eval_feeds = tfp.build_feed_snapshot(community_edges, args.eval_cutoff, feed_likes)

    train_pos_all = tfp.positive_edges_in_window(user_edges, args.train_start, args.train_end)
    eval_pos_all = tfp.positive_edges_in_window(user_edges, args.eval_start, args.eval_end)
    train_pos = tfp.cap_pairs(train_pos_all, args.max_train_pos, random.Random(args.seed + 101))
    eval_pos = tfp.cap_pairs(eval_pos_all, args.max_eval_pos, random.Random(args.seed + 202))
    train_forbidden = tfp.any_edges_until(user_edges, args.train_end)
    eval_forbidden = tfp.any_edges_until(user_edges, args.eval_end)

    log(f"Train positives: {len(train_pos):,} sampled from {len(train_pos_all):,}")
    log(f"Eval positives: {len(eval_pos):,} sampled from {len(eval_pos_all):,}")

    eval_neg, eval_neg_types = tfp.build_negative_set(
        "twohop",
        random.Random(args.seed + 202),
        eval_pos,
        eval_graph,
        eval_feeds,
        eval_forbidden,
        1.0,
        "eval",
    )
    eval_pairs = eval_pos + eval_neg
    eval_y = np.array([1] * len(eval_pos) + [0] * len(eval_neg), dtype=np.uint8)
    eval_types = np.array(["positive"] * len(eval_pos) + eval_neg_types)
    eval_sources = [u for u, _ in eval_pairs]

    hard_pairs, hard_y, hard_types = tfp.sample_hard_ranking_candidates(
        random.Random(args.seed + 303),
        eval_pos,
        eval_graph,
        eval_feeds,
        eval_forbidden,
        args.hard_negatives_per_source,
        args.eval_candidate_difficulty,
    )

    log("Building shared evaluation features")
    X_eval_base = tfp.build_features(eval_pairs, eval_graph, eval_feeds, user_meta, "bakeoff eval features")
    X_hard_base = tfp.build_features(hard_pairs, eval_graph, eval_feeds, user_meta, "bakeoff hard-ranking features")

    train_cache: dict[int, tuple[pd.DataFrame, np.ndarray, list[str], list[str]]] = {}
    results: list[dict[str, float | int | str]] = []
    for spec in specs:
        negs = spec.train_ranking_negatives_per_source
        if negs not in train_cache:
            log(f"Building training candidates/features for {negs} hard negatives per source")
            train_pairs, train_y, train_example_types = tfp.sample_hard_ranking_candidates(
                random.Random(args.seed + 101 + negs),
                train_pos,
                train_graph,
                train_feeds,
                train_forbidden,
                negs,
                args.train_candidate_difficulty,
            )
            train_order = np.random.default_rng(args.seed + 909 + negs).permutation(len(train_pairs))
            train_pairs = [train_pairs[i] for i in train_order]
            train_y = train_y[train_order]
            train_example_types = [train_example_types[i] for i in train_order]
            X_train_base = tfp.build_features(train_pairs, train_graph, train_feeds, user_meta, f"bakeoff train features x{negs}")
            train_sources = [u for u, _ in train_pairs]
            train_cache[negs] = (X_train_base, train_y, train_sources, train_example_types)

        X_train_base, train_y, train_sources, train_example_types = train_cache[negs]
        metrics = run_spec(
            args,
            spec,
            X_train_base,
            train_y,
            train_sources,
            train_example_types,
            X_eval_base,
            eval_pairs,
            eval_y,
            eval_types,
            eval_sources,
            X_hard_base,
            hard_pairs,
            hard_y,
            hard_types,
            args.output_dir,
            len(train_pos_all),
            len(eval_pos_all),
        )
        results.append(metrics)

    write_comparison_report(args.output_dir, specs, results, args)
    log(f"Wrote comparison report to {args.output_dir / 'comparison_report.md'}")


if __name__ == "__main__":
    main()
