from ._spec import ModelSpec


SPEC = ModelSpec(
    name="lightgbm_conservative_source_normalized",
    title="Regularized LightGBM LambdaRank + Source-Normalized Features",
    model="lgbm_ranker",
    description="Regularized LambdaRank plus within-source z-score, percentile, and min-max features.",
    source_normalized=True,
    lgbm_estimators=700,
    lgbm_learning_rate=0.025,
    lgbm_num_leaves=31,
    lgbm_min_child_samples=50,
    lgbm_reg_lambda=8.0,
    lgbm_subsample=0.8,
    lgbm_colsample_bytree=0.8,
)

