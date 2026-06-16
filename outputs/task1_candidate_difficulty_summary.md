# Task 1 Candidate Difficulty Summary

This diagnostic compares three source-level candidate generation modes.

For every mode, each source user is evaluated on:

- hidden future follows for that source
- `50` sampled non-edge candidates

Training remains unchanged: the models are still trained with hard source-level ranking candidates. Only the evaluation candidate list changes.

## Candidate Modes

| mode | candidate mixture | purpose |
|---|---|---|
| `baseline` | 100% random candidates | Easiest sanity check. Tests whether positives can beat arbitrary non-follows. |
| `easy` | 60% random, 20% popular, 15% same-feed, 5% two-hop | Medium difficulty. Adds some plausible candidates while staying mostly random. |
| `hard` | 10% random, 15% popular, 25% same-feed, 50% two-hop | Main final evaluation. Most candidates are plausible near-misses. |

All three bakeoffs use the same setup:

- Train positives: `3000`
- Eval positives: `1500`
- Evaluation negatives per source: `50`
- Embedding dimension: `8`
- Temporal features: enabled

## Recall@10 Across Candidate Modes

| model | baseline | easy | hard |
|---|---:|---:|---:|
| `structural_heuristic` | 0.931719 | 0.866797 | 0.542500 |
| `lightgbm_conservative` | 0.876685 | 0.855617 | 0.727810 |
| `hist_gradient_boosting` | 0.874187 | 0.856972 | 0.720766 |
| `lightgbm_more_hard_negatives` | 0.853510 | 0.843804 | 0.714358 |
| `extra_trees_ranking` | 0.852064 | 0.834470 | 0.686359 |
| `lightgbm_ranker` | 0.849172 | 0.836722 | 0.725643 |
| `lightgbm_conservative_source_normalized` | 0.847120 | 0.843206 | 0.717387 |
| `pairwise_logistic_ranker` | 0.836703 | 0.822012 | 0.681922 |
| `mlp_reranker` | 0.829027 | 0.806264 | 0.702463 |
| `lightgbm_source_normalized` | 0.790532 | 0.821668 | 0.729688 |

## MRR Across Candidate Modes

| model | baseline | easy | hard |
|---|---:|---:|---:|
| `structural_heuristic` | 0.782180 | 0.535020 | 0.247627 |
| `extra_trees_ranking` | 0.631529 | 0.565815 | 0.352593 |
| `hist_gradient_boosting` | 0.585104 | 0.549799 | 0.407984 |
| `pairwise_logistic_ranker` | 0.547904 | 0.489692 | 0.329440 |
| `lightgbm_ranker` | 0.547748 | 0.517441 | 0.400267 |
| `lightgbm_conservative` | 0.555559 | 0.520974 | 0.403035 |
| `lightgbm_conservative_source_normalized` | 0.545844 | 0.525350 | 0.399106 |
| `lightgbm_more_hard_negatives` | 0.544680 | 0.508296 | 0.395666 |
| `mlp_reranker` | 0.509896 | 0.454578 | 0.366848 |
| `lightgbm_source_normalized` | 0.500239 | 0.509164 | 0.394359 |

## Interpretation

- The candidate list difficulty matters a lot.
- The all-random `baseline` mode is very easy. The structural heuristic reaches `0.931719` Recall@10 because random negatives are often obviously unrelated.
- The `easy` mode is a useful middle setting. It still gives every model a softer test than the final hard setup.
- The `hard` mode is the best final evaluation because it tests whether the model can beat plausible near-misses, not just arbitrary non-follows.
- The final project should still emphasize the hard-candidate results. The baseline/easy runs are excellent supporting evidence that the hard evaluation is intentionally conservative.

## Output Folders

- Baseline bakeoff: `outputs/task1_model_bakeoff_baseline_candidates/`
- Easy-candidate bakeoff: `outputs/task1_model_bakeoff_easy_candidates/`
- Hard bakeoff: `outputs/task1_model_bakeoff/`
