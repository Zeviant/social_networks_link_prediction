# Task 1 Model Bakeoff Report

Task: controlled temporal Bluesky follow-link reranking. Each source user is evaluated on a candidate list that includes hidden future follows plus sampled non-edges.

## Shared Setup

- Train positives sampled: `3000`
- Eval positives sampled: `1500`
- Embedding dimension: `8`
- Evaluation negatives per source: `50`
- Training candidate difficulty: `hard`
- Evaluation candidate difficulty: `baseline`
- Temporal features: `True`
- Pairwise diagnostic negatives: `twohop`

## Model Ranking

| rank | run | model | ROC AUC | AP | hard MRR | hard Hits@10 | hard Recall@10 | hard NDCG@10 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `structural_heuristic` | Structural Heuristic | 0.5807 | 0.5681 | 0.7822 | 0.9418 | 0.9317 | 0.8110 |
| 2 | `lightgbm_conservative` | Regularized LightGBM LambdaRank | 0.7424 | 0.7463 | 0.5556 | 0.8918 | 0.8767 | 0.6195 |
| 3 | `hist_gradient_boosting` | HistGradientBoosting Baseline | 0.7396 | 0.7358 | 0.5851 | 0.8902 | 0.8742 | 0.6422 |
| 4 | `lightgbm_more_hard_negatives` | LightGBM LambdaRank + More Training Negatives | 0.7371 | 0.7435 | 0.5447 | 0.8705 | 0.8535 | 0.6051 |
| 5 | `extra_trees_ranking` | ExtraTrees Ranking Baseline | 0.6984 | 0.6956 | 0.6315 | 0.8672 | 0.8521 | 0.6702 |
| 6 | `lightgbm_ranker` | LightGBM LambdaRank | 0.7417 | 0.7427 | 0.5477 | 0.8672 | 0.8492 | 0.6065 |
| 7 | `lightgbm_conservative_source_normalized` | Regularized LightGBM LambdaRank + Source-Normalized Features | 0.7163 | 0.7118 | 0.5458 | 0.8656 | 0.8471 | 0.6037 |
| 8 | `pairwise_logistic_ranker` | Pairwise Logistic Ranker | 0.7044 | 0.6810 | 0.5479 | 0.8574 | 0.8367 | 0.6045 |
| 9 | `mlp_reranker` | Neural MLP Reranker | 0.7216 | 0.6913 | 0.5099 | 0.8475 | 0.8290 | 0.5713 |
| 10 | `lightgbm_source_normalized` | LightGBM LambdaRank + Source-Normalized Features | 0.6968 | 0.6927 | 0.5002 | 0.8123 | 0.7905 | 0.5524 |

## Interpretation

- Best run by hard Recall@10: `structural_heuristic` with `0.931719`.
- The main metric is the hard source-level ranking block, not pairwise AUC/AP.
- Pairwise AUC/AP remain useful diagnostics, but they can disagree with ranking quality.
- Structural/common-neighbor baselines are included because recent link-prediction work emphasizes pairwise structural signals over plain node-classification-style GNNs.

## Model Notes

- `structural_heuristic`: No-learning baseline that combines common-neighbor, resource-allocation, path-count, recency, popularity, reverse-follow, and feed-overlap signals.
- `lightgbm_conservative`: More conservative LambdaRank configuration from earlier tuning notes.
- `hist_gradient_boosting`: Scikit-learn histogram gradient boosting classifier over the same temporal pair features.
- `lightgbm_more_hard_negatives`: Champion model trained with 50 hard negatives per source instead of 25.
- `extra_trees_ranking`: Tree-ensemble classifier trained on source-level hard candidate lists.
- `lightgbm_ranker`: Current champion family: LambdaRank trained directly on source-level candidate groups.
- `lightgbm_conservative_source_normalized`: Regularized LambdaRank plus within-source z-score, percentile, and min-max features.
- `pairwise_logistic_ranker`: Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.
- `mlp_reranker`: Small neural reranker over the same structural, temporal, feed, metadata, and embedding features. This is the practical neural comparison model.
- `lightgbm_source_normalized`: Champion model plus within-source z-score, percentile, and min-max features.

## Research Context

- ELPH/BUDDY motivates efficient structural link-prediction features instead of expensive subgraph extraction: https://openreview.net/forum?id=m1oqEOAozQU
- LightGBM LGBMRanker directly supports learning-to-rank groups: https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html

## Files

- `comparison_metrics.csv`: all model metrics in machine-readable form.
- Per-model subfolders may be pruned after comparison to keep the shared project compact.