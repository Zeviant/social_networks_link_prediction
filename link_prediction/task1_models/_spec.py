from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    title: str
    model: str
    description: str
    source_normalized: bool = False
    train_ranking_negatives_per_source: int = 25
    pairwise_rank_negatives_per_positive: int = 10
    lgbm_estimators: int = 500
    lgbm_learning_rate: float = 0.035
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 30
    lgbm_reg_lambda: float = 3.0
    lgbm_subsample: float = 0.85
    lgbm_colsample_bytree: float = 0.85

