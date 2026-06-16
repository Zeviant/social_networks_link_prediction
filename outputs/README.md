# Output Folder Guide

This folder now keeps only compact Task 1 controlled temporal follow-link prediction results.

Large generated prediction tables and per-run narrative summaries were removed before sharing. The general interpretation is in `../docs/RANKED_LINK_PREDICTION_NOTES.md`.

Current runs:

- `temporal_follow_prediction_lgbm_temporal_ranking`: selected final all-around model metrics and feature importance.
- `temporal_follow_prediction_twohop_scaled`: earlier pairwise-trained two-hop baseline metrics and feature importance.
- `task1_model_bakeoff`: compact model comparison report and metrics CSV used to justify the selected model.
- `task1_model_bakeoff_baseline_candidates`: diagnostic bakeoff with all-random evaluation candidates.
- `task1_model_bakeoff_easy_candidates`: diagnostic bakeoff with easier evaluation candidates.
- `task1_candidate_difficulty_summary.md`: compares baseline, easy, and hard candidate bakeoffs.
- `report_figures`: PNG figures exported by `../notebooks/task1_report_visualizations.ipynb`.

Main project notes:

- `../docs/RANKED_LINK_PREDICTION_NOTES.md`
- `../docs/SOTA_RESEARCH_NOTES.md`
- `../notebooks/task1_report_visualizations.ipynb`
