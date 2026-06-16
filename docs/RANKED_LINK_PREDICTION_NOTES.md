# BlueTempNet Controlled Temporal Link Prediction Notes

This file is the current Task 1-only project summary.

## Final Task

Given the Bluesky graph before cutoff time `T`, a source user `u`, and a plausible candidate list of target users `v`, rank the candidates by how likely `u` is to follow each target during the future window `[T, T + delta)`.

In validation, the hidden future follow is included in the candidate list. The model is judged by how highly it ranks that future edge above hard negative candidates.

## Default Time Split

- Train graph/features: follows before `2024-04-01T00:00:00.000Z`
- Train positives: follows from `2024-04-01T00:00:00.000Z` to `2024-05-01T00:00:00.000Z`
- Eval graph/features: follows before `2024-05-01T00:00:00.000Z`
- Eval positives: follows from `2024-05-01T00:00:00.000Z` to `2024-05-12T00:00:00.000Z`

## Dataset Facts

- `graph_dimension2_to_share.gexf` is the main member/user graph.
- The graph has directed signed user-user edges; this project uses positive follow edges.
- Block edges are ignored in the current model.
- `user_metadata_to_share.csv` provides user follower, follow, and post counts.
- `feed_metadata_to_share.csv` and `graph_dimension3_to_share.gexf` provide feed/community context.

## Main Implementation

- Script: `link_prediction/temporal_follow_prediction.py`
- Model bakeoff runner: `link_prediction/run_task1_bakeoff.py`
- Model specs: `link_prediction/task1_models/`
- Selected final model mode: `--train-mode ranking --model lgbm_ranker --temporal-features`
- Candidate-list evaluation: `--ranking-negatives-per-source 50`

The hard candidate lists combine:

- two-hop non-edges
- same-feed candidates
- popular targets
- random targets

## Feature Families

- Directed and undirected graph degrees
- Common successors, common predecessors, and common undirected neighbors
- Visible reverse follow
- Two-hop path counts and bounded length-3 path counts
- Adamic-Adar, resource allocation, Jaccard, Salton, Sorensen, HPI, and HDI overlap features
- Feed overlap and shared feed-like features
- User metadata features
- SVD graph embedding similarity features
- Temporal activity and recency features such as recent source outgoing follows and recent target incoming follows

## Selected Final Model

Output folder:

- `outputs/temporal_follow_prediction_lgbm_temporal_ranking/`

Command:

```powershell
python link_prediction\temporal_follow_prediction.py --train-mode ranking --train-ranking-negatives-per-source 25 --negative-strategy twohop --max-train-pos 5000 --max-eval-pos 3000 --embedding-dim 8 --ranking-negatives-per-source 50 --model lgbm_ranker --temporal-features --output-dir outputs\temporal_follow_prediction_lgbm_temporal_ranking
```

Main results:

- Pairwise two-hop ROC AUC: `0.751840`
- Pairwise two-hop average precision: `0.752824`
- Hard ranking MRR: `0.420815`
- Hard Hits@10: `0.763669`
- Hard Recall@10: `0.722294`
- Hard NDCG@10: `0.468812`

Interpretation:

- Ranking-style training is much better aligned with the project goal than ordinary pairwise classification.
- LightGBM LambdaRank with temporal features is the selected final all-around model.
- Pairwise AUC/AP should be reported as diagnostics, while MRR, Hits@K, Recall@K, and NDCG@K are the main metrics.

## Task 1 Model Bakeoff: 2026-06-15

Output folder:

- `outputs/task1_model_bakeoff/`

The retained bakeoff output is a compact report and metrics CSV. Per-model run folders were removed after the comparison to keep the final directory focused.

Scripts:

- `link_prediction/run_task1_bakeoff.py`
- `link_prediction/write_task1_comparison_report.py`
- `link_prediction/task1_models/*.py`

Shared bakeoff setup:

- Train positives sampled: `3000`
- Eval positives sampled: `1500`
- Hard negatives requested per source: `50`
- Hard candidate rows: `62500`
- Embedding dimension: `8`
- Temporal features: enabled

Comparison summary:

| rank | run | hard MRR | hard Recall@10 | hard NDCG@10 |
|---:|---|---:|---:|---:|
| 1 | `lightgbm_source_normalized` | `0.394359` | `0.729688` | `0.454141` |
| 2 | `lightgbm_conservative` | `0.403035` | `0.727810` | `0.460223` |
| 3 | `lightgbm_ranker` | `0.400267` | `0.725643` | `0.456858` |
| 4 | `hist_gradient_boosting` | `0.407984` | `0.720766` | `0.460180` |
| 5 | `lightgbm_conservative_source_normalized` | `0.399106` | `0.717387` | `0.454209` |
| 6 | `lightgbm_more_hard_negatives` | `0.395666` | `0.714358` | `0.449804` |
| 7 | `mlp_reranker` | `0.366848` | `0.702463` | `0.424018` |
| 8 | `extra_trees_ranking` | `0.352593` | `0.686359` | `0.409565` |
| 9 | `pairwise_logistic_ranker` | `0.329440` | `0.681922` | `0.393943` |
| 10 | `structural_heuristic` | `0.247627` | `0.542500` | `0.294744` |

Interpretation:

- LightGBM variants occupy the top of the Recall@10 ranking.
- HistGradientBoosting is a strong non-ranking-objective baseline and gets the best bakeoff MRR.
- The neural MLP reranker is competitive but does not beat boosted trees.
- The structural heuristic confirms that common-neighbor/path/recency signals are meaningful, but learning a ranking model on top of them is much stronger.
- The final report can justify the selected plain temporal LightGBM ranker because it directly optimizes grouped ranking, is consistently among the best bakeoff models, and has the strongest retained larger all-around run.

## Baseline Kept for Comparison

Output folder:

- `outputs/temporal_follow_prediction_twohop_scaled/`

This run uses a pairwise-trained model with two-hop negatives and a scaled hard-ranking test.

Main results:

- Pairwise two-hop ROC AUC: `0.745693`
- Pairwise two-hop average precision: `0.764040`
- Hard ranking MRR: `0.085160`
- Hard Hits@10: `0.142220`
- Hard Recall@10: `0.117347`
- Hard NDCG@10: `0.061300`

Interpretation:

- The pairwise model can distinguish positives from individual hard negatives.
- It is weak at source-level ranking.
- This contrast supports using a learning-to-rank objective.

## Candidate Difficulty Diagnostic

Output folder:

- `outputs/task1_model_bakeoff_baseline_candidates/`
- `outputs/task1_model_bakeoff_easy_candidates/`
- `outputs/task1_model_bakeoff/`

Summary:

- `outputs/task1_candidate_difficulty_summary.md`

This diagnostic keeps ranking-mode training candidates hard, but evaluates all bakeoff models on three candidate-list difficulties:

- `baseline`: all random negatives
- `easy`: mostly random negatives with some popular, feed, and two-hop candidates
- `hard`: the original candidate list, mostly two-hop and same-feed plausible near-misses

Main result:

- The plain `lightgbm_ranker` gets `0.849172` baseline Recall@10, `0.836722` easy Recall@10, and `0.725643` hard Recall@10 on the same bakeoff scale.
- The all-random baseline is much easier, especially for simple structural heuristics.
- The hard setting is still the best final evaluation because it asks the model to beat plausible near-misses.

Interpretation:

- The original hard candidates are meaningfully challenging.
- The baseline and easy runs are useful sanity checks, but the final report should emphasize the hard-candidate results because they are more realistic and less inflated.

## Recommended Final Story

The final project should present a controlled temporal link prediction system:

1. Use chronological splits to avoid future leakage.
2. Build hard candidate lists per source user.
3. Train a LightGBM LambdaRank model with graph, temporal, feed, metadata, and embedding features.
4. Evaluate with source-level ranking metrics.
5. Use feature importance to explain what the model learns.

The strongest claim is:

> A temporal learning-to-rank formulation substantially improves Bluesky follow-link prediction compared with a pairwise classifier, especially when evaluated by source-level ranking metrics.
