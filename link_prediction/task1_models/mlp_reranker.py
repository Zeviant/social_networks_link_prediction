from ._spec import ModelSpec


SPEC = ModelSpec(
    name="mlp_reranker",
    title="Neural MLP Reranker",
    model="mlp",
    description=(
        "Small neural reranker over the same structural, temporal, feed, metadata, "
        "and embedding features. This is the practical neural comparison model."
    ),
)

