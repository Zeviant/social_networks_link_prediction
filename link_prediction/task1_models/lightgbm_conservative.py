from ._spec import ModelSpec


SPEC = ModelSpec(
    name="lightgbm_conservative",
    title="Regularized LightGBM LambdaRank",
    model="lgbm_ranker",
    description="More conservative LambdaRank configuration from earlier tuning notes.",
    lgbm_estimators=700,
    lgbm_learning_rate=0.025,
    lgbm_num_leaves=31,
    lgbm_min_child_samples=50,
    lgbm_reg_lambda=8.0,
    lgbm_subsample=0.8,
    lgbm_colsample_bytree=0.8,
)

