from ._spec import ModelSpec


SPEC = ModelSpec(
    name="structural_heuristic",
    title="Structural Heuristic",
    model="structural_heuristic",
    description=(
        "No-learning baseline that combines common-neighbor, resource-allocation, "
        "path-count, recency, popularity, reverse-follow, and feed-overlap signals."
    ),
)

