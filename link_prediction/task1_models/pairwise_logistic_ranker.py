from ._spec import ModelSpec


SPEC = ModelSpec(
    name="pairwise_logistic_ranker",
    title="Pairwise Logistic Ranker",
    model="pairlogit",
    description="Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.",
    pairwise_rank_negatives_per_positive=15,
)

