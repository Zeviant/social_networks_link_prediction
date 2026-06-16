# SOTA Research Notes for Controlled Temporal Link Prediction

This project is now focused on one task:

> Given a Bluesky graph snapshot before cutoff time `T`, a source user `u`, and a candidate list containing the hidden future follow target, rank candidate users `v` by how likely `u` is to follow `v` in the future window.

## Relevant Directions

- Temporal graph neural networks such as TGAT, TGN, CAW, GraphMixer, and DyGFormer model timestamped interactions directly.
- Temporal benchmark practice emphasizes chronological splits, hard negatives, and ranking metrics such as MRR, Hits@K, Recall@K, and NDCG@K.
- Learning-to-rank objectives such as LambdaRank are a natural fit because each source user defines a query group of candidate targets.
- Strong tabular baselines remain valuable because they are fast, interpretable, and can combine graph structure, temporal activity, feed overlap, metadata, and embedding features.

## Sources

- TGAT: https://arxiv.org/abs/2002.07962
- TGN: https://arxiv.org/abs/2006.10637
- CAW: https://arxiv.org/abs/2101.05974
- GraphMixer: https://arxiv.org/abs/2302.11636
- DyGFormer / DyGLib: https://arxiv.org/abs/2303.13047
- Temporal Graph Benchmark: https://arxiv.org/abs/2307.01026
- SEAL static link prediction: https://proceedings.neurips.cc/paper/2018/hash/53f0d7c537d99b3824f0f99d62ea2428-Abstract.html
- LightGBM LGBMRanker: https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html

## Project Implication

For the remaining project time, the best direction is to present `LightGBM LGBMRanker + temporal features` as a strong controlled reranking baseline. It is much cheaper than implementing a full temporal GNN and easier to explain from feature importances.

Temporal GNNs are reasonable future work, but they are not the best use of a short final-project timeline.
