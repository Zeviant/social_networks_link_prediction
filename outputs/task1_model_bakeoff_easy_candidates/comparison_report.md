# Task 1 Model Bakeoff Report

Task: controlled temporal Bluesky follow-link reranking. Each source user is evaluated on a candidate list that includes hidden future follows plus sampled non-edges.

## Shared Setup

- Train positives sampled: `3000`
- Eval positives sampled: `1500`
- Embedding dimension: `8`
- Evaluation negatives per source: `50`
- Training candidate difficulty: `hard`
- Evaluation candidate difficulty: `easy`
- Temporal features: `True`
- Pairwise diagnostic negatives: `twohop`

## Model Ranking

| rank | run | model | ROC AUC | AP | hard MRR | hard Hits@10 | hard Recall@10 | hard NDCG@10 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `structural_heuristic` | Structural Heuristic | 0.5930 | 0.5854 | 0.5350 | 0.8820 | 0.8668 | 0.6062 |
| 2 | `hist_gradient_boosting` | HistGradientBoosting Baseline | 0.7582 | 0.7589 | 0.5498 | 0.8754 | 0.8570 | 0.6104 |
| 3 | `lightgbm_conservative` | Regularized LightGBM LambdaRank | 0.7528 | 0.7567 | 0.5210 | 0.8730 | 0.8556 | 0.5875 |
| 4 | `lightgbm_more_hard_negatives` | LightGBM LambdaRank + More Training Negatives | 0.7486 | 0.7503 | 0.5083 | 0.8631 | 0.8438 | 0.5738 |
| 5 | `lightgbm_conservative_source_normalized` | Regularized LightGBM LambdaRank + Source-Normalized Features | 0.7428 | 0.7349 | 0.5253 | 0.8598 | 0.8432 | 0.5880 |
| 6 | `lightgbm_ranker` | LightGBM LambdaRank | 0.7547 | 0.7564 | 0.5174 | 0.8549 | 0.8367 | 0.5811 |
| 7 | `extra_trees_ranking` | ExtraTrees Ranking Baseline | 0.7136 | 0.7157 | 0.5658 | 0.8500 | 0.8345 | 0.6168 |
| 8 | `pairwise_logistic_ranker` | Pairwise Logistic Ranker | 0.7100 | 0.6969 | 0.4897 | 0.8451 | 0.8220 | 0.5569 |
| 9 | `lightgbm_source_normalized` | LightGBM LambdaRank + Source-Normalized Features | 0.7524 | 0.7482 | 0.5092 | 0.8393 | 0.8217 | 0.5700 |
| 10 | `mlp_reranker` | Neural MLP Reranker | 0.7343 | 0.7189 | 0.4546 | 0.8238 | 0.8063 | 0.5232 |

## Interpretation

- Best run by hard Recall@10: `structural_heuristic` with `0.866797`.
- The main metric is the hard source-level ranking block, not pairwise AUC/AP.
- Pairwise AUC/AP remain useful diagnostics, but they can disagree with ranking quality.
- Structural/common-neighbor baselines are included because recent link-prediction work emphasizes pairwise structural signals over plain node-classification-style GNNs.

## Model Notes

- `structural_heuristic`: No-learning baseline that combines common-neighbor, resource-allocation, path-count, recency, popularity, reverse-follow, and feed-overlap signals.
- `hist_gradient_boosting`: Scikit-learn histogram gradient boosting classifier over the same temporal pair features.
- `lightgbm_conservative`: More conservative LambdaRank configuration from earlier tuning notes.
- `lightgbm_more_hard_negatives`: Champion model trained with 50 hard negatives per source instead of 25.
- `lightgbm_conservative_source_normalized`: Regularized LambdaRank plus within-source z-score, percentile, and min-max features.
- `lightgbm_ranker`: Current champion family: LambdaRank trained directly on source-level candidate groups.
- `extra_trees_ranking`: Tree-ensemble classifier trained on source-level hard candidate lists.
- `pairwise_logistic_ranker`: Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.
- `lightgbm_source_normalized`: Champion model plus within-source z-score, percentile, and min-max features.
- `mlp_reranker`: Small neural reranker over the same structural, temporal, feed, metadata, and embedding features. This is the practical neural comparison model.

## Research Context

- ELPH/BUDDY motivates efficient structural link-prediction features instead of expensive subgraph extraction: https://openreview.net/forum?id=m1oqEOAozQU
- LightGBM LGBMRanker directly supports learning-to-rank groups: https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html

## Files

- `comparison_metrics.csv`: all model metrics in machine-readable form.
- Per-model run folders were pruned after comparison to keep the final project directory focused.
