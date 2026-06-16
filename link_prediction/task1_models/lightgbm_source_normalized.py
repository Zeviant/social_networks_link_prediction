from ._spec import ModelSpec


SPEC = ModelSpec(
    name="lightgbm_source_normalized",
    title="LightGBM LambdaRank + Source-Normalized Features",
    model="lgbm_ranker",
    description="Champion model plus within-source z-score, percentile, and min-max features.",
    source_normalized=True,
)

