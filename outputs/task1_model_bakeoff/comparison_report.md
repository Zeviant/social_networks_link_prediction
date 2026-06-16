# Task 1 Model Bakeoff Report

Task: controlled temporal Bluesky follow-link reranking. Each source user is evaluated on a hard candidate list that includes hidden future follows plus sampled plausible non-edges.

## Model Ranking

| rank | run | model | ROC AUC | AP | hard MRR | hard Hits@10 | hard Recall@10 | hard NDCG@10 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `lightgbm_source_normalized` | LightGBM LambdaRank + Source-Normalized Features | 0.6918 | 0.6875 | 0.3944 | 0.7590 | 0.7297 | 0.4541 |
| 2 | `lightgbm_conservative` | Regularized LightGBM LambdaRank | 0.7363 | 0.7419 | 0.4030 | 0.7582 | 0.7278 | 0.4602 |
| 3 | `lightgbm_ranker` | LightGBM LambdaRank | 0.7388 | 0.7420 | 0.4003 | 0.7549 | 0.7256 | 0.4569 |
| 4 | `hist_gradient_boosting` | HistGradientBoosting Baseline | 0.7344 | 0.7405 | 0.4080 | 0.7492 | 0.7208 | 0.4602 |
| 5 | `lightgbm_conservative_source_normalized` | Regularized LightGBM LambdaRank + Source-Normalized Features | 0.6996 | 0.7013 | 0.3991 | 0.7500 | 0.7174 | 0.4542 |
| 6 | `lightgbm_more_hard_negatives` | LightGBM LambdaRank + More Training Negatives | 0.7306 | 0.7344 | 0.3957 | 0.7418 | 0.7144 | 0.4498 |
| 7 | `mlp_reranker` | Neural MLP Reranker | 0.7250 | 0.7104 | 0.3668 | 0.7320 | 0.7025 | 0.4240 |
| 8 | `extra_trees_ranking` | ExtraTrees Ranking Baseline | 0.6922 | 0.6926 | 0.3526 | 0.7139 | 0.6864 | 0.4096 |
| 9 | `pairwise_logistic_ranker` | Pairwise Logistic Ranker | 0.6837 | 0.6733 | 0.3294 | 0.7123 | 0.6819 | 0.3939 |
| 10 | `structural_heuristic` | Structural Heuristic | 0.5795 | 0.5771 | 0.2476 | 0.5689 | 0.5425 | 0.2947 |

## Shared Setup

- Eval positives used: `1500`
- Hard candidate rows: `62500`
- Hard negatives requested per source: `50`
- Embedding dimension: `8`
- Temporal features: `True`

## Interpretation

- Best hard Recall@10: `lightgbm_source_normalized` with `0.729688`.
- Best hard MRR: `hist_gradient_boosting` with `0.407984`.
- Best hard NDCG@10: `lightgbm_conservative` with `0.460223`.
- Pairwise AUC/AP are diagnostics; the source-level hard-ranking metrics are the main comparison.
- The selected final all-around model is the plain temporal `lightgbm_ranker`: it is consistently near the top in the bakeoff and performs best overall in the larger retained run.

## Model Notes

- `lightgbm_source_normalized`: Champion model plus within-source z-score, percentile, and min-max features.
- `lightgbm_conservative`: More conservative LambdaRank configuration from earlier tuning notes.
- `lightgbm_ranker`: Current champion family: LambdaRank trained directly on source-level candidate groups.
- `hist_gradient_boosting`: Scikit-learn histogram gradient boosting classifier over the same temporal pair features.
- `lightgbm_conservative_source_normalized`: Regularized LambdaRank plus within-source z-score, percentile, and min-max features.
- `lightgbm_more_hard_negatives`: Champion model trained with 50 hard negatives per source instead of 25.
- `mlp_reranker`: Small neural reranker over the same structural, temporal, feed, metadata, and embedding features. This is the practical neural comparison model.
- `extra_trees_ranking`: Tree-ensemble classifier trained on source-level hard candidate lists.
- `pairwise_logistic_ranker`: Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.
- `structural_heuristic`: No-learning baseline that combines common-neighbor, resource-allocation, path-count, recency, popularity, reverse-follow, and feed-overlap signals.

## Research Context

- ELPH/BUDDY motivates efficient structural link-prediction features instead of expensive subgraph extraction: https://openreview.net/forum?id=m1oqEOAozQU
- LightGBM LGBMRanker directly supports learning-to-rank groups: https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html

## Files

- `comparison_metrics.csv`: all model metrics in machine-readable form.
- Per-model run folders were pruned after comparison to keep the final project directory focused.
