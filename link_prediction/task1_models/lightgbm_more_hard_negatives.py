from ._spec import ModelSpec


SPEC = ModelSpec(
    name="lightgbm_more_hard_negatives",
    title="LightGBM LambdaRank + More Training Negatives",
    model="lgbm_ranker",
    description="Champion model trained with 50 hard negatives per source instead of 25.",
    train_ranking_negatives_per_source=50,
)

