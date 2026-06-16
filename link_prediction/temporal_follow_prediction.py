"""
Temporal follow-link prediction for BlueTempNet.

This script starts with the clearest project formulation:
predict future directed follow links among Bluesky feed members, ignoring block
edges for the first model. It uses time-based splits so features are computed
from the past and labels come from the future.

Default experiment:
  - train features: follow graph before 2024-04-01
  - train positives: follows from 2024-04-01 through 2024-04-30
  - eval features: follow graph before 2024-05-01
  - eval positives: follows from 2024-05-01 through 2024-05-11

Outputs are written to outputs/temporal_follow_prediction/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

try:
    from lightgbm import LGBMRanker
except ImportError:  # pragma: no cover - optional dependency
    LGBMRanker = None


GEXF_NS = "{http://www.gexf.net/1.2draft}"


def log(message: str) -> None:
    print(time.strftime("[%H:%M:%S]"), message, flush=True)


@dataclass
class GraphSnapshot:
    out_sets: dict[str, set[str]]
    in_sets: dict[str, set[str]]
    und_sets: dict[str, set[str]]
    follow_edges: set[tuple[str, str]]
    nodes: list[str]
    node_to_idx: dict[str, int]
    src_svd: np.ndarray | None = None
    dst_svd: np.ndarray | None = None
    und_svd: np.ndarray | None = None
    trans_src_svd: np.ndarray | None = None
    trans_dst_svd: np.ndarray | None = None
    recent_out_7: dict[str, int] | None = None
    recent_in_7: dict[str, int] | None = None
    recent_out_30: dict[str, int] | None = None
    recent_in_30: dict[str, int] | None = None
    last_out_days: dict[str, float] | None = None
    last_in_days: dict[str, float] | None = None
    recent_out_sets_30: dict[str, set[str]] | None = None
    recent_in_sets_30: dict[str, set[str]] | None = None


@dataclass
class FeedSnapshot:
    user_feeds: dict[str, set[str]]
    feed_users: dict[str, list[str]]
    feed_like_count: dict[str, float]


def parse_gexf_edges_to_csv(gexf_path: Path, csv_path: Path) -> None:
    """Stream a GEXF file into a compact edge CSV: source,target,sign,edge,time."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    attr_map: dict[str, dict[str, str]] = {"edge": {}, "node": {}}
    current_class: str | None = None

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target", "sign", "edge", "time"])
        writer.writeheader()

        for event, elem in ET.iterparse(gexf_path, events=("start", "end")):
            tag = elem.tag
            if event == "start" and tag == GEXF_NS + "attributes":
                current_class = elem.attrib.get("class")
            elif event == "end" and tag == GEXF_NS + "attributes":
                current_class = None
                elem.clear()
            elif event == "end" and tag == GEXF_NS + "attribute":
                if current_class in ("edge", "node"):
                    attr_map[current_class][elem.attrib["id"]] = elem.attrib["title"]
                elem.clear()
            elif event == "end" and tag == GEXF_NS + "edge":
                values = {"source": elem.attrib["source"], "target": elem.attrib["target"], "sign": "", "edge": "", "time": ""}
                for attvalue in elem.iter(GEXF_NS + "attvalue"):
                    title = attr_map["edge"].get(attvalue.attrib.get("for", ""), "")
                    if title in ("sign", "edge", "time"):
                        values[title] = attvalue.attrib.get("value", "")
                writer.writerow(values)
                elem.clear()


def ensure_edge_caches(data_dir: Path, processed_dir: Path) -> tuple[Path, Path]:
    member_csv = processed_dir / "member_user_edges.csv"
    community_csv = processed_dir / "community_edges.csv"

    if not member_csv.exists():
        log("Parsing member user-user graph into processed/member_user_edges.csv")
        parse_gexf_edges_to_csv(data_dir / "networks_to_share" / "graph_dimension2_to_share.gexf", member_csv)
    else:
        log("Using cached processed/member_user_edges.csv")

    if not community_csv.exists():
        log("Parsing community graph into processed/community_edges.csv")
        parse_gexf_edges_to_csv(data_dir / "networks_to_share" / "graph_dimension3_to_share.gexf", community_csv)
    else:
        log("Using cached processed/community_edges.csv")

    return member_csv, community_csv


def read_user_metadata(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "metadata_to_share" / "user_metadata_to_share.csv"
    df = pd.read_csv(path, usecols=["node_id", "followers_count", "follows_count", "posts_count"])
    df["node_id"] = df["node_id"].astype(str)
    return df.set_index("node_id")


def read_feed_like_counts(data_dir: Path) -> dict[str, float]:
    path = data_dir / "metadata_to_share" / "feed_metadata_to_share.csv"
    df = pd.read_csv(path, usecols=["node_id", "like_count"])
    return dict(zip(df["node_id"].astype(str), df["like_count"].astype(float)))


def load_user_edges(member_csv: Path) -> pd.DataFrame:
    log("Loading cached member user-user edges")
    df = pd.read_csv(member_csv, dtype={"source": "string", "target": "string", "sign": "Int8", "time": "string"})
    df = df[["source", "target", "sign", "time"]].dropna(subset=["source", "target", "sign", "time"])
    return df


def load_community_edges(community_csv: Path) -> pd.DataFrame:
    log("Loading cached community edges")
    df = pd.read_csv(community_csv, dtype={"source": "string", "target": "string", "edge": "string", "time": "string"})
    df = df[["source", "target", "edge", "time"]].dropna(subset=["source", "target", "edge", "time"])
    return df


def svd_embeddings_from_edges(
    follow_edges: set[tuple[str, str]],
    nodes: list[str],
    node_to_idx: dict[str, int],
    dim: int,
    seed: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if dim <= 0 or len(nodes) < 4 or not follow_edges:
        return None, None, None, None, None

    n = len(nodes)
    k = min(dim, max(2, n - 2))
    rows = np.fromiter((node_to_idx[u] for u, _ in follow_edges), dtype=np.int64, count=len(follow_edges))
    cols = np.fromiter((node_to_idx[v] for _, v in follow_edges), dtype=np.int64, count=len(follow_edges))
    adj = sparse.csr_matrix((np.ones(len(follow_edges), dtype=np.float32), (rows, cols)), shape=(n, n), dtype=np.float32)

    log(f"Computing SVD embeddings: nodes={n:,}, edges={len(follow_edges):,}, dim={k}")
    u, s, vt = svds(adj, k=k, random_state=seed)
    order = np.argsort(s)[::-1]
    s, u, vt = s[order], u[:, order], vt[order, :]
    root_s = np.sqrt(np.maximum(s, 1e-9)).astype(np.float32)
    src = (u * root_s).astype(np.float32)
    dst = (vt.T * root_s).astype(np.float32)

    undirected = (adj + adj.T).astype(np.float32)
    undirected.data[:] = 1.0
    u2, s2, _ = svds(undirected, k=k, random_state=seed)
    order = np.argsort(s2)[::-1]
    s2, u2 = s2[order], u2[:, order]
    und = (u2 * np.sqrt(np.maximum(s2, 1e-9)).astype(np.float32)).astype(np.float32)

    out_sum = np.asarray(adj.sum(axis=1)).ravel()
    inv_out = np.zeros(n, dtype=np.float32)
    inv_out[out_sum > 0] = 1.0 / out_sum[out_sum > 0]
    transition = sparse.diags(inv_out).dot(adj).tocsr()
    trans_u, trans_s, trans_vt = svds(transition, k=k, random_state=seed)
    order = np.argsort(trans_s)[::-1]
    trans_s, trans_u, trans_vt = trans_s[order], trans_u[:, order], trans_vt[order, :]
    trans_root = np.sqrt(np.maximum(trans_s, 1e-9)).astype(np.float32)
    trans_src = (trans_u * trans_root).astype(np.float32)
    trans_dst = (trans_vt.T * trans_root).astype(np.float32)

    return src, dst, und, trans_src, trans_dst


def build_snapshot(edges: pd.DataFrame, cutoff: str, embedding_dim: int, seed: int, temporal_features: bool = False) -> GraphSnapshot:
    visible = edges[(edges["sign"] == 1) & (edges["time"] < cutoff)]
    if temporal_features:
        visible = visible.copy()
        visible["_dt"] = pd.to_datetime(visible["time"], utc=True, errors="coerce")
        visible = visible.dropna(subset=["_dt"])
        cutoff_dt = pd.Timestamp(cutoff)
        if cutoff_dt.tzinfo is None:
            cutoff_dt = cutoff_dt.tz_localize("UTC")
        else:
            cutoff_dt = cutoff_dt.tz_convert("UTC")
    out_sets: dict[str, set[str]] = {}
    in_sets: dict[str, set[str]] = {}
    und_sets: dict[str, set[str]] = {}
    follow_edges: set[tuple[str, str]] = set()
    recent_out_7: dict[str, int] = {}
    recent_in_7: dict[str, int] = {}
    recent_out_30: dict[str, int] = {}
    recent_in_30: dict[str, int] = {}
    last_out_days: dict[str, float] = {}
    last_in_days: dict[str, float] = {}
    recent_out_sets_30: dict[str, set[str]] = {}
    recent_in_sets_30: dict[str, set[str]] = {}

    columns = ["source", "target", "_dt"] if temporal_features else ["source", "target"]
    for row in tqdm(visible[columns].itertuples(index=False, name=None), total=len(visible), desc=f"follow graph < {cutoff}"):
        if temporal_features:
            u, v, edge_dt = row
        else:
            u, v = row
            edge_dt = None
        u = str(u)
        v = str(v)
        if u == v:
            continue
        follow_edges.add((u, v))
        out_sets.setdefault(u, set()).add(v)
        in_sets.setdefault(v, set()).add(u)
        und_sets.setdefault(u, set()).add(v)
        und_sets.setdefault(v, set()).add(u)
        if temporal_features and edge_dt is not None:
            age_days = max(0.0, (cutoff_dt - edge_dt).total_seconds() / 86400.0)
            last_out_days[u] = min(last_out_days.get(u, float("inf")), age_days)
            last_in_days[v] = min(last_in_days.get(v, float("inf")), age_days)
            if age_days <= 30.0:
                recent_out_30[u] = recent_out_30.get(u, 0) + 1
                recent_in_30[v] = recent_in_30.get(v, 0) + 1
                recent_out_sets_30.setdefault(u, set()).add(v)
                recent_in_sets_30.setdefault(v, set()).add(u)
            if age_days <= 7.0:
                recent_out_7[u] = recent_out_7.get(u, 0) + 1
                recent_in_7[v] = recent_in_7.get(v, 0) + 1

    nodes = sorted(set(out_sets) | set(in_sets) | set(und_sets))
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    src_svd, dst_svd, und_svd, trans_src_svd, trans_dst_svd = svd_embeddings_from_edges(
        follow_edges, nodes, node_to_idx, embedding_dim, seed
    )
    return GraphSnapshot(
        out_sets=out_sets,
        in_sets=in_sets,
        und_sets=und_sets,
        follow_edges=follow_edges,
        nodes=nodes,
        node_to_idx=node_to_idx,
        src_svd=src_svd,
        dst_svd=dst_svd,
        und_svd=und_svd,
        trans_src_svd=trans_src_svd,
        trans_dst_svd=trans_dst_svd,
        recent_out_7=recent_out_7 if temporal_features else None,
        recent_in_7=recent_in_7 if temporal_features else None,
        recent_out_30=recent_out_30 if temporal_features else None,
        recent_in_30=recent_in_30 if temporal_features else None,
        last_out_days=last_out_days if temporal_features else None,
        last_in_days=last_in_days if temporal_features else None,
        recent_out_sets_30=recent_out_sets_30 if temporal_features else None,
        recent_in_sets_30=recent_in_sets_30 if temporal_features else None,
    )


def build_feed_snapshot(community: pd.DataFrame, cutoff: str, feed_like_count: dict[str, float]) -> FeedSnapshot:
    joins = community[(community["edge"] == "join") & (community["time"] < cutoff)]
    user_feeds: dict[str, set[str]] = {}
    feed_users: dict[str, set[str]] = {}
    for u, feed in tqdm(joins[["source", "target"]].itertuples(index=False, name=None), total=len(joins), desc=f"feed joins < {cutoff}"):
        u = str(u)
        feed = str(feed)
        user_feeds.setdefault(u, set()).add(feed)
        feed_users.setdefault(feed, set()).add(u)
    return FeedSnapshot(
        user_feeds=user_feeds,
        feed_users={feed: sorted(users) for feed, users in feed_users.items()},
        feed_like_count=feed_like_count,
    )


def positive_edges_in_window(edges: pd.DataFrame, start: str, end: str) -> list[tuple[str, str]]:
    df = edges[(edges["sign"] == 1) & (edges["time"] >= start) & (edges["time"] < end)]
    pairs = [(str(u), str(v)) for u, v in df[["source", "target"]].itertuples(index=False, name=None) if str(u) != str(v)]
    return sorted(set(pairs))


def any_edges_until(edges: pd.DataFrame, end: str) -> set[tuple[str, str]]:
    df = edges[edges["time"] < end]
    return set((str(u), str(v)) for u, v in df[["source", "target"]].itertuples(index=False, name=None) if str(u) != str(v))


def sample_negatives(
    rng: random.Random,
    nodes: list[str],
    forbidden: set[tuple[str, str]],
    n: int,
    desc: str,
) -> list[tuple[str, str]]:
    if not nodes:
        raise ValueError("Cannot sample negatives: no visible nodes.")

    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(100_000, n * 100)
    bar = tqdm(total=n, desc=desc)
    while len(negatives) < n and attempts < max_attempts:
        attempts += 1
        u = rng.choice(nodes)
        v = rng.choice(nodes)
        if u == v:
            continue
        pair = (u, v)
        if pair in forbidden or pair in negatives:
            continue
        negatives.add(pair)
        bar.update(1)
    bar.close()

    if len(negatives) < n:
        raise RuntimeError(f"Only sampled {len(negatives):,}/{n:,} negatives after {attempts:,} attempts.")
    return list(negatives)


def sample_source_conditioned_negatives(
    rng: random.Random,
    positives: list[tuple[str, str]],
    nodes: list[str],
    forbidden: set[tuple[str, str]],
    negative_ratio: float,
    desc: str,
) -> list[tuple[str, str]]:
    """Sample negatives with the same source-user distribution as positives."""
    target_count = int(round(len(positives) * negative_ratio))
    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(100_000, target_count * 200)
    bar = tqdm(total=target_count, desc=desc)

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        u, _ = rng.choice(positives)
        v = rng.choice(nodes)
        if u == v:
            continue
        pair = (u, v)
        if pair in forbidden or pair in negatives:
            continue
        negatives.add(pair)
        bar.update(1)
    bar.close()

    if len(negatives) < target_count:
        raise RuntimeError(f"Only sampled {len(negatives):,}/{target_count:,} source-conditioned negatives.")
    return list(negatives)


def sample_target_conditioned_negatives(
    rng: random.Random,
    positives: list[tuple[str, str]],
    nodes: list[str],
    forbidden: set[tuple[str, str]],
    negative_ratio: float,
    desc: str,
) -> list[tuple[str, str]]:
    """Sample negatives with the same target-user distribution as positives."""
    target_count = int(round(len(positives) * negative_ratio))
    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(100_000, target_count * 200)
    bar = tqdm(total=target_count, desc=desc)

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        _, v = rng.choice(positives)
        u = rng.choice(nodes)
        if u == v:
            continue
        pair = (u, v)
        if pair in forbidden or pair in negatives:
            continue
        negatives.add(pair)
        bar.update(1)
    bar.close()

    if len(negatives) < target_count:
        raise RuntimeError(f"Only sampled {len(negatives):,}/{target_count:,} target-conditioned negatives.")
    return list(negatives)


def sample_two_hop_negatives(
    rng: random.Random,
    positives: list[tuple[str, str]],
    graph: GraphSnapshot,
    forbidden: set[tuple[str, str]],
    negative_ratio: float,
    desc: str,
) -> list[tuple[str, str]]:
    """Sample non-edges that are close to the source through a visible two-hop path."""
    target_count = int(round(len(positives) * negative_ratio))
    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(100_000, target_count * 500)
    bar = tqdm(total=target_count, desc=desc)

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        u, _ = rng.choice(positives)
        first_hop = graph.out_sets.get(u) or graph.und_sets.get(u)
        if not first_hop:
            continue
        middle = rng.choice(tuple(first_hop))
        candidates = graph.out_sets.get(middle) or graph.und_sets.get(middle)
        if not candidates:
            continue
        v = rng.choice(tuple(candidates))
        if u == v:
            continue
        pair = (u, v)
        if pair in forbidden or pair in negatives:
            continue
        negatives.add(pair)
        bar.update(1)
    bar.close()

    if len(negatives) < target_count:
        raise RuntimeError(f"Only sampled {len(negatives):,}/{target_count:,} two-hop negatives.")
    return list(negatives)


def sample_feed_overlap_negatives(
    rng: random.Random,
    positives: list[tuple[str, str]],
    feeds: FeedSnapshot,
    forbidden: set[tuple[str, str]],
    negative_ratio: float,
    desc: str,
) -> list[tuple[str, str]]:
    """Sample non-edges where source and target have joined at least one same feed."""
    positives_with_feeds = [(u, v) for u, v in positives if feeds.user_feeds.get(u)]
    if not positives_with_feeds:
        raise ValueError("Cannot sample feed-overlap negatives: positive sources have no visible feeds.")

    target_count = int(round(len(positives) * negative_ratio))
    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = max(100_000, target_count * 500)
    bar = tqdm(total=target_count, desc=desc)

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        u, _ = rng.choice(positives_with_feeds)
        feed = rng.choice(tuple(feeds.user_feeds[u]))
        candidates = feeds.feed_users.get(feed, [])
        if not candidates:
            continue
        v = rng.choice(candidates)
        if u == v:
            continue
        pair = (u, v)
        if pair in forbidden or pair in negatives:
            continue
        negatives.add(pair)
        bar.update(1)
    bar.close()

    if len(negatives) < target_count:
        raise RuntimeError(f"Only sampled {len(negatives):,}/{target_count:,} feed-overlap negatives.")
    return list(negatives)


def top_in_degree_nodes(graph: GraphSnapshot, limit: int = 20_000) -> list[str]:
    """Popular targets are useful hard negatives in source-level ranking."""
    return [
        node
        for node, _ in sorted(graph.in_sets.items(), key=lambda item: len(item[1]), reverse=True)[:limit]
    ]


def choose_candidate_pool(
    rng: random.Random,
    difficulty: str,
    first_hop: tuple[str, ...],
    source_feeds: tuple[str, ...],
    graph: GraphSnapshot,
    feeds: FeedSnapshot,
    popular_targets: list[str],
) -> tuple[str, tuple[str, ...] | list[str]]:
    """Pick one candidate source pool for a source-level ranking negative."""
    if difficulty == "baseline":
        return "random", graph.nodes

    pools: list[tuple[str, tuple[str, ...] | list[str], float]] = []

    if first_hop:
        middle = rng.choice(first_hop)
        twohop_pool = tuple(graph.out_sets.get(middle) or graph.und_sets.get(middle) or ())
        if twohop_pool:
            pools.append(("twohop", twohop_pool, 0.50 if difficulty == "hard" else 0.05))

    if source_feeds:
        feed = rng.choice(source_feeds)
        feed_pool = feeds.feed_users.get(feed, [])
        if feed_pool:
            pools.append(("feed", feed_pool, 0.25 if difficulty == "hard" else 0.15))

    if popular_targets:
        pools.append(("popular", popular_targets, 0.15 if difficulty == "hard" else 0.20))

    pools.append(("random", graph.nodes, 0.10 if difficulty == "hard" else 0.60))

    total_weight = sum(weight for _, _, weight in pools)
    threshold = rng.random() * total_weight
    cumulative = 0.0
    for kind, pool, weight in pools:
        cumulative += weight
        if threshold <= cumulative:
            return kind, pool
    kind, pool, _ = pools[-1]
    return kind, pool


def sample_hard_ranking_candidates(
    rng: random.Random,
    positives: list[tuple[str, str]],
    graph: GraphSnapshot,
    feeds: FeedSnapshot,
    forbidden: set[tuple[str, str]],
    negatives_per_source: int,
    difficulty: str = "hard",
) -> tuple[list[tuple[str, str]], np.ndarray, list[str]]:
    """Build per-source candidate lists with many plausible false targets.

    Positives are future follows for that source. Baseline negatives are fully
    random. Easy negatives are mostly random with some popular/feed/two-hop
    structure. Hard negatives emphasize two-hop and same-feed candidates.
    """
    if difficulty not in {"baseline", "easy", "hard"}:
        raise ValueError(f"Unknown candidate difficulty: {difficulty}")

    positives_by_source: dict[str, set[str]] = {}
    for u, v in positives:
        positives_by_source.setdefault(u, set()).add(v)

    popular_targets = top_in_degree_nodes(graph)
    pairs: list[tuple[str, str]] = []
    labels: list[int] = []
    example_types: list[str] = []

    bar = tqdm(total=len(positives_by_source), desc=f"{difficulty} ranking candidates x{negatives_per_source}")
    for u, pos_targets in positives_by_source.items():
        for v in sorted(pos_targets):
            pairs.append((u, v))
            labels.append(1)
            example_types.append("positive")

        negatives: set[tuple[str, str]] = set()
        attempts = 0
        max_attempts = max(10_000, negatives_per_source * 500)
        first_hop = tuple(graph.out_sets.get(u) or graph.und_sets.get(u) or ())
        source_feeds = tuple(feeds.user_feeds.get(u, ()))

        while len(negatives) < negatives_per_source and attempts < max_attempts:
            attempts += 1
            kind, candidate_pool = choose_candidate_pool(rng, difficulty, first_hop, source_feeds, graph, feeds, popular_targets)
            if not candidate_pool:
                continue
            v = rng.choice(candidate_pool)
            pair = (u, v)
            if u == v or v in pos_targets or pair in forbidden or pair in negatives:
                continue
            negatives.add(pair)
            pairs.append(pair)
            labels.append(0)
            example_types.append(kind)

        bar.update(1)
    bar.close()

    return pairs, np.asarray(labels, dtype=np.uint8), example_types


def sample_negative_bucket(
    strategy: str,
    rng: random.Random,
    positives: list[tuple[str, str]],
    graph: GraphSnapshot,
    feeds: FeedSnapshot,
    forbidden: set[tuple[str, str]],
    negative_ratio: float,
    desc_prefix: str,
) -> list[tuple[str, str]]:
    if strategy == "random":
        return sample_negatives(rng, graph.nodes, forbidden, int(round(len(positives) * negative_ratio)), f"{desc_prefix} random negatives")
    if strategy == "source":
        return sample_source_conditioned_negatives(rng, positives, graph.nodes, forbidden, negative_ratio, f"{desc_prefix} source negatives")
    if strategy == "target":
        return sample_target_conditioned_negatives(rng, positives, graph.nodes, forbidden, negative_ratio, f"{desc_prefix} target negatives")
    if strategy == "twohop":
        return sample_two_hop_negatives(rng, positives, graph, forbidden, negative_ratio, f"{desc_prefix} two-hop negatives")
    if strategy == "feed":
        return sample_feed_overlap_negatives(rng, positives, feeds, forbidden, negative_ratio, f"{desc_prefix} feed-overlap negatives")
    raise ValueError(f"Unknown negative strategy: {strategy}")


def build_negative_set(
    strategy: str,
    rng: random.Random,
    positives: list[tuple[str, str]],
    graph: GraphSnapshot,
    feeds: FeedSnapshot,
    forbidden: set[tuple[str, str]],
    negative_ratio: float,
    desc_prefix: str,
) -> tuple[list[tuple[str, str]], list[str]]:
    if strategy != "mixed":
        negatives = sample_negative_bucket(strategy, rng, positives, graph, feeds, forbidden, negative_ratio, desc_prefix)
        return negatives, [strategy] * len(negatives)

    strategies = ["source", "target", "twohop", "feed"]
    per_strategy_ratio = negative_ratio / len(strategies)
    all_negatives: list[tuple[str, str]] = []
    all_types: list[str] = []
    already_used: set[tuple[str, str]] = set()
    for bucket in strategies:
        bucket_forbidden = forbidden | already_used
        negatives = sample_negative_bucket(bucket, rng, positives, graph, feeds, bucket_forbidden, per_strategy_ratio, desc_prefix)
        all_negatives.extend(negatives)
        all_types.extend([bucket] * len(negatives))
        already_used.update(negatives)
    return all_negatives, all_types


def intersection_size(a: set[str], b: set[str]) -> int:
    if not a or not b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    return sum(x in b for x in a)


def ratio(num: float, den: float) -> float:
    return 0.0 if den <= 0 else float(num) / float(den)


def weighted_common(a: set[str], b: set[str], degree_lookup: dict[str, int], mode: str) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    total = 0.0
    for node in a:
        if node not in b:
            continue
        deg = float(degree_lookup.get(node, 0))
        if mode == "adamic_adar" and deg > 1:
            total += 1.0 / math.log1p(deg)
        elif mode == "resource_allocation" and deg > 0:
            total += 1.0 / deg
    return total


def count_length3_paths(u: str, v: str, graph: GraphSnapshot, limit: int = 40) -> int:
    """Approximate directed length-3 paths u -> a -> b -> v with bounded fanout."""
    first_hop = graph.out_sets.get(u, set())
    if not first_hop:
        return 0
    count = 0
    for i, a in enumerate(first_hop):
        if i >= limit:
            break
        for j, b in enumerate(graph.out_sets.get(a, set())):
            if j >= limit:
                break
            if v in graph.out_sets.get(b, set()):
                count += 1
    return count


def safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if den <= 0 else float(np.dot(a, b) / den)


def embedding_pair_features(
    graph: GraphSnapshot,
    u: str,
    v: str,
    A: np.ndarray | None,
    B: np.ndarray | None,
    prefix: str,
) -> dict[str, float]:
    if A is None or B is None or u not in graph.node_to_idx or v not in graph.node_to_idx:
        return {
            f"{prefix}_dot": 0.0,
            f"{prefix}_cosine": 0.0,
            f"{prefix}_l2": 0.0,
            f"{prefix}_reverse_dot": 0.0,
            f"{prefix}_reverse_cosine": 0.0,
        }
    ui = graph.node_to_idx[u]
    vi = graph.node_to_idx[v]
    au, bv = A[ui], B[vi]
    av, bu = A[vi], B[ui]
    return {
        f"{prefix}_dot": float(np.dot(au, bv)),
        f"{prefix}_cosine": safe_cos(au, bv),
        f"{prefix}_l2": float(np.linalg.norm(au - bv)),
        f"{prefix}_reverse_dot": float(np.dot(av, bu)),
        f"{prefix}_reverse_cosine": safe_cos(av, bu),
    }


def metadata_values(meta: pd.DataFrame, node: str) -> tuple[float, float, float]:
    if node not in meta.index:
        return 0.0, 0.0, 0.0
    row = meta.loc[node]
    return float(row["followers_count"]), float(row["follows_count"]), float(row["posts_count"])


def build_features(
    pairs: list[tuple[str, str]],
    graph: GraphSnapshot,
    feeds: FeedSnapshot,
    meta: pd.DataFrame,
    desc: str,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    und_degrees = {node: len(neigh) for node, neigh in graph.und_sets.items()}
    for u, v in tqdm(pairs, desc=desc):
        out_u = graph.out_sets.get(u, set())
        out_v = graph.out_sets.get(v, set())
        in_u = graph.in_sets.get(u, set())
        in_v = graph.in_sets.get(v, set())
        und_u = graph.und_sets.get(u, set())
        und_v = graph.und_sets.get(v, set())
        recent_out_u = graph.recent_out_sets_30.get(u, set()) if graph.recent_out_sets_30 else set()
        recent_in_v = graph.recent_in_sets_30.get(v, set()) if graph.recent_in_sets_30 else set()
        fu = feeds.user_feeds.get(u, set())
        fv = feeds.user_feeds.get(v, set())

        common_succ = intersection_size(out_u, out_v)
        common_pred = intersection_size(in_u, in_v)
        paths_uv = intersection_size(out_u, in_v)
        recent_paths_uv = intersection_size(recent_out_u, in_v)
        recent_target_paths_uv = intersection_size(out_u, recent_in_v)
        recent_recent_paths_uv = intersection_size(recent_out_u, recent_in_v)
        paths_vu = intersection_size(out_v, in_u)
        common_und = intersection_size(und_u, und_v)
        shared_feeds = fu & fv if fu and fv else set()
        out_to_in_union = len(out_u) + len(in_v) - paths_uv
        length3_uv = count_length3_paths(u, v, graph)
        length3_vu = count_length3_paths(v, u, graph)
        directed_degree_product = len(out_u) * len(in_v)
        undirected_degree_product = len(und_u) * len(und_v)

        u_followers, u_follows, u_posts = metadata_values(meta, u)
        v_followers, v_follows, v_posts = metadata_values(meta, v)

        shared_feed_likes = [feeds.feed_like_count.get(feed, 0.0) for feed in shared_feeds]
        row = {
                "reverse_follow_visible": float((v, u) in graph.follow_edges),
                "paths_uv": float(paths_uv),
                "recent_paths_uv": float(recent_paths_uv),
                "recent_target_paths_uv": float(recent_target_paths_uv),
                "recent_recent_paths_uv": float(recent_recent_paths_uv),
                "paths_vu": float(paths_vu),
                "length3_uv": float(length3_uv),
                "length3_vu": float(length3_vu),
                "common_successors": float(common_succ),
                "common_predecessors": float(common_pred),
                "common_undirected_neighbors": float(common_und),
                "adamic_adar_undirected": weighted_common(und_u, und_v, und_degrees, "adamic_adar"),
                "resource_allocation_undirected": weighted_common(und_u, und_v, und_degrees, "resource_allocation"),
                "adamic_adar_out_in": weighted_common(out_u, in_v, und_degrees, "adamic_adar"),
                "resource_allocation_out_in": weighted_common(out_u, in_v, und_degrees, "resource_allocation"),
                "jaccard_successors": ratio(common_succ, len(out_u) + len(out_v) - common_succ),
                "jaccard_predecessors": ratio(common_pred, len(in_u) + len(in_v) - common_pred),
                "jaccard_undirected": ratio(common_und, len(und_u) + len(und_v) - common_und),
                "jaccard_out_in": ratio(paths_uv, out_to_in_union),
                "path_strength_out_in": ratio(paths_uv, math.sqrt(max(1, directed_degree_product))),
                "recent_path_strength_out_in": ratio(recent_paths_uv, math.sqrt(max(1, len(recent_out_u) * len(in_v)))),
                "path_share_of_source_out": ratio(paths_uv, len(out_u)),
                "path_share_of_target_in": ratio(paths_uv, len(in_v)),
                "recent_path_share_of_source_out": ratio(recent_paths_uv, len(recent_out_u)),
                "recent_path_share_of_target_in": ratio(recent_paths_uv, len(in_v)),
                "salton_undirected": ratio(common_und, math.sqrt(len(und_u) * len(und_v))),
                "sorensen_undirected": ratio(2.0 * common_und, len(und_u) + len(und_v)),
                "hpi_undirected": ratio(common_und, min(len(und_u), len(und_v))),
                "hdi_undirected": ratio(common_und, max(len(und_u), len(und_v))),
                "out_deg_u": float(len(out_u)),
                "in_deg_u": float(len(in_u)),
                "out_deg_v": float(len(out_v)),
                "in_deg_v": float(len(in_v)),
                "und_deg_u": float(len(und_u)),
                "und_deg_v": float(len(und_v)),
                "log_out_deg_u": math.log1p(len(out_u)),
                "log_in_deg_v": math.log1p(len(in_v)),
                "recent_out_7_u": float((graph.recent_out_7 or {}).get(u, 0)),
                "recent_in_7_v": float((graph.recent_in_7 or {}).get(v, 0)),
                "recent_out_30_u": float((graph.recent_out_30 or {}).get(u, 0)),
                "recent_in_30_v": float((graph.recent_in_30 or {}).get(v, 0)),
                "log_recent_out_7_u": math.log1p((graph.recent_out_7 or {}).get(u, 0)),
                "log_recent_in_7_v": math.log1p((graph.recent_in_7 or {}).get(v, 0)),
                "log_recent_out_30_u": math.log1p((graph.recent_out_30 or {}).get(u, 0)),
                "log_recent_in_30_v": math.log1p((graph.recent_in_30 or {}).get(v, 0)),
                "last_out_days_u": float((graph.last_out_days or {}).get(u, 9999.0)),
                "last_in_days_v": float((graph.last_in_days or {}).get(v, 9999.0)),
                "log1p_last_out_days_u": math.log1p((graph.last_out_days or {}).get(u, 9999.0)),
                "log1p_last_in_days_v": math.log1p((graph.last_in_days or {}).get(v, 9999.0)),
                "out_u_x_in_v": float(len(out_u) * len(in_v)),
                "log_out_u_x_in_v": math.log1p(directed_degree_product),
                "und_u_x_und_v": float(undirected_degree_product),
                "log_und_u_x_und_v": math.log1p(undirected_degree_product),
                "out_u_plus_in_v": float(len(out_u) + len(in_v)),
                "abs_out_u_minus_in_v": float(abs(len(out_u) - len(in_v))),
                "out_u_to_in_v_ratio": ratio(len(out_u), len(in_v)),
                "in_v_to_out_u_ratio": ratio(len(in_v), len(out_u)),
                "shared_feeds": float(len(shared_feeds)),
                "jaccard_feeds": ratio(len(shared_feeds), len(fu) + len(fv) - len(shared_feeds)),
                "feed_containment_u": ratio(len(shared_feeds), len(fu)),
                "feed_containment_v": ratio(len(shared_feeds), len(fv)),
                "feeds_u": float(len(fu)),
                "feeds_v": float(len(fv)),
                "shared_feed_like_sum": float(sum(shared_feed_likes)),
                "shared_feed_like_max": float(max(shared_feed_likes) if shared_feed_likes else 0.0),
                "u_followers": u_followers,
                "u_follows": u_follows,
                "u_posts": u_posts,
                "v_followers": v_followers,
                "v_follows": v_follows,
                "v_posts": v_posts,
                "log_u_followers": math.log1p(u_followers),
                "log_v_followers": math.log1p(v_followers),
                "log_u_follows": math.log1p(u_follows),
                "log_v_follows": math.log1p(v_follows),
                "log_u_posts": math.log1p(u_posts),
                "log_v_posts": math.log1p(v_posts),
            }
        row.update(embedding_pair_features(graph, u, v, graph.src_svd, graph.dst_svd, "svd_directed"))
        row.update(embedding_pair_features(graph, u, v, graph.und_svd, graph.und_svd, "svd_undirected"))
        row.update(embedding_pair_features(graph, u, v, graph.trans_src_svd, graph.trans_dst_svd, "svd_transition"))
        rows.append(row)

    return pd.DataFrame(rows).replace([np.inf, -np.inf], 0.0).fillna(0.0)


def cap_pairs(pairs: list[tuple[str, str]], max_count: int | None, rng: random.Random) -> list[tuple[str, str]]:
    if max_count is None or len(pairs) <= max_count:
        return pairs
    return rng.sample(pairs, max_count)


def rank01(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    if len(values) == 1:
        ranks[:] = 0.0
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(values))
    return ranks


def add_source_normalized_features(X: pd.DataFrame, sources: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    if columns is None:
        columns = [
            "log_in_deg_v",
            "log_v_followers",
            "svd_directed_cosine",
            "svd_undirected_cosine",
            "svd_transition_cosine",
            "paths_uv",
            "path_strength_out_in",
            "shared_feeds",
            "jaccard_feeds",
            "hpi_undirected",
        ]
    available = [column for column in columns if column in X.columns]
    if not available:
        return X

    result = X.copy()
    source_series = pd.Series(sources, index=result.index, dtype="string")
    grouped = result[available].groupby(source_series, sort=False)
    means = grouped.transform("mean")
    stds = grouped.transform("std").replace(0.0, 1.0).fillna(1.0)
    ranks = grouped.rank(method="average", pct=True)
    maxes = grouped.transform("max")
    mins = grouped.transform("min")
    spans = (maxes - mins).replace(0.0, 1.0).fillna(1.0)

    for column in available:
        result[f"srcnorm_{column}_z"] = ((result[column] - means[column]) / stds[column]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        result[f"srcnorm_{column}_pct"] = ranks[column].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        result[f"srcnorm_{column}_minmax"] = ((result[column] - mins[column]) / spans[column]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return result


class PairwiseLogisticRanker:
    def __init__(self, seed: int, negatives_per_positive: int = 10):
        self.seed = seed
        self.negatives_per_positive = negatives_per_positive
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=seed),
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray, sources: list[str]):
        rng = random.Random(self.seed + 404)
        X_np = X.to_numpy(dtype=np.float32)
        y_np = np.asarray(y, dtype=np.uint8)
        source_to_indices: dict[str, list[int]] = {}
        for i, source in enumerate(sources):
            source_to_indices.setdefault(str(source), []).append(i)

        diffs: list[np.ndarray] = []
        labels: list[int] = []
        for indices in source_to_indices.values():
            pos_idx = [i for i in indices if y_np[i] == 1]
            neg_idx = [i for i in indices if y_np[i] == 0]
            if not pos_idx or not neg_idx:
                continue
            for pi in pos_idx:
                chosen_neg = neg_idx
                if len(chosen_neg) > self.negatives_per_positive:
                    chosen_neg = rng.sample(chosen_neg, self.negatives_per_positive)
                for ni in chosen_neg:
                    diff = X_np[pi] - X_np[ni]
                    diffs.append(diff)
                    labels.append(1)
                    diffs.append(-diff)
                    labels.append(0)

        if not diffs:
            raise ValueError("Pairwise ranker needs at least one source with both positive and negative candidates.")
        self.model.fit(np.vstack(diffs), np.asarray(labels, dtype=np.uint8))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self.model.decision_function(X)
        probs = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - probs, probs])


class StructuralHeuristicScorer:
    """No-learning baseline using the main structural signals from link-prediction literature."""

    WEIGHTS = {
        "paths_uv": 1.60,
        "resource_allocation_out_in": 1.35,
        "adamic_adar_out_in": 1.20,
        "recent_paths_uv": 0.95,
        "recent_target_paths_uv": 0.70,
        "common_undirected_neighbors": 0.65,
        "hpi_undirected": 0.65,
        "svd_transition_cosine": 0.55,
        "svd_undirected_cosine": 0.45,
        "log_in_deg_v": 0.60,
        "log_recent_in_30_v": 0.55,
        "log_v_followers": 0.35,
        "log1p_last_in_days_v": -0.40,
        "reverse_follow_visible": 0.35,
        "shared_feeds": 0.25,
    }

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None):
        self.columns_ = [column for column in self.WEIGHTS if column in X.columns]
        if not self.columns_:
            raise ValueError("No structural heuristic features are available.")
        train = X[self.columns_].astype(float)
        self.means_ = train.mean()
        self.stds_ = train.std().replace(0.0, 1.0).fillna(1.0)
        return self

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        z = ((X[self.columns_].astype(float) - self.means_) / self.stds_).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        weights = np.asarray([self.WEIGHTS[column] for column in self.columns_], dtype=float)
        return z.to_numpy(dtype=float) @ weights

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self.decision_function(X)
        scores = np.clip(scores / 4.0, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - probs, probs])


def train_model(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int,
    sources: list[str] | None = None,
    pairwise_rank_negatives_per_positive: int = 10,
    lgbm_estimators: int = 500,
    lgbm_learning_rate: float = 0.035,
    lgbm_num_leaves: int = 63,
    lgbm_min_child_samples: int = 30,
    lgbm_reg_lambda: float = 3.0,
    lgbm_subsample: float = 0.85,
    lgbm_colsample_bytree: float = 0.85,
):
    if model_name == "structural_heuristic":
        model = StructuralHeuristicScorer()
        return model.fit(X, y)

    if model_name == "lgbm_ranker":
        if LGBMRanker is None:
            raise ImportError("lightgbm is not installed. Run: python -m pip install lightgbm")
        if sources is None:
            raise ValueError("lgbm_ranker requires source ids for query groups.")
        order = np.argsort(np.asarray(sources, dtype=str), kind="stable")
        X_sorted = X.iloc[order]
        y_sorted = np.asarray(y)[order]
        sorted_sources = np.asarray(sources, dtype=str)[order]
        _, group_counts = np.unique(sorted_sources, return_counts=True)
        model = LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=lgbm_estimators,
            learning_rate=lgbm_learning_rate,
            num_leaves=lgbm_num_leaves,
            min_child_samples=lgbm_min_child_samples,
            subsample=lgbm_subsample,
            colsample_bytree=lgbm_colsample_bytree,
            reg_lambda=lgbm_reg_lambda,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_sorted, y_sorted, group=group_counts.tolist())
        return model

    if model_name == "pairlogit":
        if sources is None:
            raise ValueError("pairlogit requires source ids for pairwise ranking training.")
        model = PairwiseLogisticRanker(seed, pairwise_rank_negatives_per_positive)
        return model.fit(X, y, sources)

    if model_name == "hgb":
        model = HistGradientBoostingClassifier(
            max_iter=600,
            learning_rate=0.035,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=5.0,
            random_state=seed,
            class_weight="balanced",
        )
    elif model_name == "mlp":
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(96, 48),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=1024,
                learning_rate_init=0.001,
                max_iter=120,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=8,
                random_state=seed,
                verbose=False,
            ),
        )
    else:
        model = ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=30,
            class_weight="balanced_subsample",
            bootstrap=True,
            max_samples=0.85,
            n_jobs=-1,
            random_state=seed,
        )
    model.fit(X, y)
    return model


def model_scores(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.asarray(model.predict(X), dtype=float)


def feature_importance(model, columns: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif isinstance(model, PairwiseLogisticRanker):
        values = np.abs(model.model.named_steps["logisticregression"].coef_[0])
    elif isinstance(model, StructuralHeuristicScorer):
        weight_map = {column: abs(model.WEIGHTS.get(column, 0.0)) for column in columns}
        values = np.asarray([weight_map[column] for column in columns], dtype=float)
    else:
        values = np.zeros(len(columns), dtype=float)
    return pd.DataFrame({"feature": columns, "importance": values}).sort_values("importance", ascending=False)


def source_ranking_metrics(predictions: pd.DataFrame, ks: tuple[int, ...] = (5, 10, 20)) -> tuple[dict[str, float | int], pd.DataFrame]:
    rows: list[dict[str, float | int | str]] = []
    summary: dict[str, float | int] = {}
    grouped = predictions.groupby("source", sort=False)

    for source, group in grouped:
        positives = int(group["label"].sum())
        negatives = int((group["label"] == 0).sum())
        if positives == 0 or negatives == 0:
            continue

        ranked = group.sort_values("score", ascending=False).reset_index(drop=True)
        labels = ranked["label"].to_numpy(dtype=int)
        pos_ranks = np.flatnonzero(labels == 1) + 1
        reciprocal_rank = 1.0 / float(pos_ranks[0]) if len(pos_ranks) else 0.0
        row: dict[str, float | int | str] = {
            "source": str(source),
            "candidate_count": int(len(group)),
            "positive_count": positives,
            "negative_count": negatives,
            "mrr": reciprocal_rank,
        }
        for k in ks:
            top_k = labels[:k]
            hits = int(top_k.sum())
            ideal_hits = min(positives, k)
            discounts = 1.0 / np.log2(np.arange(2, len(top_k) + 2))
            dcg = float((top_k * discounts).sum()) if len(top_k) else 0.0
            ideal_dcg = float(discounts[:ideal_hits].sum()) if ideal_hits > 0 else 0.0
            row[f"hits@{k}"] = float(hits > 0)
            row[f"recall@{k}"] = ratio(hits, positives)
            row[f"ndcg@{k}"] = ratio(dcg, ideal_dcg)
        rows.append(row)

    ranking_df = pd.DataFrame(rows)
    summary["ranking_sources_evaluated"] = int(len(ranking_df))
    if ranking_df.empty:
        for k in ks:
            summary[f"mean_hits@{k}"] = 0.0
            summary[f"mean_recall@{k}"] = 0.0
            summary[f"mean_ndcg@{k}"] = 0.0
        summary["mean_mrr"] = 0.0
        return summary, ranking_df

    summary["mean_mrr"] = round(float(ranking_df["mrr"].mean()), 6)
    for k in ks:
        summary[f"mean_hits@{k}"] = round(float(ranking_df[f"hits@{k}"].mean()), 6)
        summary[f"mean_recall@{k}"] = round(float(ranking_df[f"recall@{k}"].mean()), 6)
        summary[f"mean_ndcg@{k}"] = round(float(ranking_df[f"ndcg@{k}"].mean()), 6)
    return summary, ranking_df


def write_summary(
    output_dir: Path,
    args: argparse.Namespace,
    metrics: dict[str, float | int | str],
    bucket_metrics: list[dict[str, float | int | str]],
    ranking_metrics: dict[str, float | int],
    hard_ranking_metrics: dict[str, float | int] | None,
    feature_imp: pd.DataFrame,
) -> None:
    top_feature_lines = ["| feature | importance |", "|---|---:|"]
    for row in feature_imp.head(20).itertuples(index=False):
        top_feature_lines.append(f"| `{row.feature}` | {float(row.importance):.6f} |")

    lines = [
        "# BlueTempNet Temporal Follow Prediction",
        "",
        "Goal: predict future directed follow links among feed members. Block edges are ignored in this first model.",
        "",
        "## Time Split",
        "",
        f"- Train feature cutoff: `{args.train_cutoff}`",
        f"- Train label window: `{args.train_start}` to `{args.train_end}`",
        f"- Evaluation feature cutoff: `{args.eval_cutoff}`",
        f"- Evaluation label window: `{args.eval_start}` to `{args.eval_end}`",
        "",
        "## Metrics",
        "",
    ]
    for key, value in metrics.items():
        lines.append(f"- `{key}`: {value}")
    bucket_lines = ["| negative set | negatives | ROC AUC | average precision |", "|---|---:|---:|---:|"]
    for row in bucket_metrics:
        bucket_lines.append(
            f"| `{row['negative_type']}` | {row['negative_count']} | {float(row['roc_auc']):.6f} | {float(row['average_precision']):.6f} |"
        )

    lines += [
        "",
        "## Metrics By Negative Set",
        "",
        "Each row compares the same positive evaluation edges against one kind of sampled non-edge. "
        "Two-hop and feed-overlap negatives are harder because they are plausible near-misses rather than arbitrary unconnected pairs.",
        "",
        "\n".join(bucket_lines),
        "",
        "## Source-Level Ranking Metrics",
        "",
        "These metrics group candidate targets by source user. They are closer to the real task: rank likely future follows for each user.",
        "",
    ]
    for key, value in ranking_metrics.items():
        lines.append(f"- `{key}`: {value}")

    if hard_ranking_metrics:
        lines += [
            "",
            "## Scaled Hard Ranking Metrics",
            "",
            f"Each source is evaluated against up to `{args.ranking_negatives_per_source}` sampled negative targets "
            f"using `{args.eval_candidate_difficulty}` candidate difficulty.",
            "",
        ]
        for key, value in hard_ranking_metrics.items():
            lines.append(f"- `{key}`: {value}")

    lines += [
        "",
        "## Top Features",
        "",
        "\n".join(top_feature_lines),
        "",
        "## Output Files",
        "",
        "- `metrics.json`: machine-readable metrics and split sizes",
        "- `metrics_by_negative_type.csv`: AUC/AP against each negative set",
        "- `ranking_metrics_by_source.csv`: source-level Hits/Recall/NDCG/MRR rows",
        "- `hard_ranking_metrics_by_source.csv`: scaled source-level ranking stress-test rows, when enabled",
        "- `hard_ranking_predictions.csv`: per-candidate labels and scores for the scaled ranking stress test, when enabled",
        "- `feature_importance.csv`: feature importance table",
        "- `eval_predictions.csv`: per-pair evaluation labels and scores",
        "- `run_summary.md`: this readable summary",
    ]
    (output_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporal follow-link prediction for BlueTempNet.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--processed-dir", type=Path, default=Path("processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "temporal_follow_prediction")
    parser.add_argument("--train-cutoff", default="2024-04-01T00:00:00.000Z")
    parser.add_argument("--train-start", default="2024-04-01T00:00:00.000Z")
    parser.add_argument("--train-end", default="2024-05-01T00:00:00.000Z")
    parser.add_argument("--eval-cutoff", default="2024-05-01T00:00:00.000Z")
    parser.add_argument("--eval-start", default="2024-05-01T00:00:00.000Z")
    parser.add_argument("--eval-end", default="2024-05-12T00:00:00.000Z")
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    parser.add_argument("--negative-strategy", choices=["random", "source", "target", "twohop", "feed", "mixed"], default="mixed")
    parser.add_argument(
        "--train-mode",
        choices=["pairwise", "ranking"],
        default="pairwise",
        help="pairwise uses the selected negative strategy; ranking trains on many hard candidates per source.",
    )
    parser.add_argument(
        "--train-ranking-negatives-per-source",
        type=int,
        default=25,
        help="Hard negatives per source when --train-mode ranking is used.",
    )
    parser.add_argument(
        "--train-candidate-difficulty",
        choices=["baseline", "easy", "hard"],
        default="hard",
        help="Candidate difficulty for ranking-mode training candidates.",
    )
    parser.add_argument(
        "--eval-candidate-difficulty",
        choices=["baseline", "easy", "hard"],
        default="hard",
        help="Candidate difficulty for the source-level ranking stress test.",
    )
    parser.add_argument("--max-train-pos", type=int, default=50_000)
    parser.add_argument("--max-eval-pos", type=int, default=20_000)
    parser.add_argument("--embedding-dim", type=int, default=32, help="SVD embedding dimension. Use 0 to disable embeddings.")
    parser.add_argument("--model", choices=["et", "hgb", "pairlogit", "lgbm_ranker", "mlp", "structural_heuristic"], default="et")
    parser.add_argument(
        "--temporal-features",
        action="store_true",
        help="Compute recent activity and recency features from visible follow timestamps.",
    )
    parser.add_argument(
        "--source-normalized-features",
        action="store_true",
        help="Add within-source percentile/z-score/min-max features for candidate-list ranking.",
    )
    parser.add_argument(
        "--pairwise-rank-negatives-per-positive",
        type=int,
        default=10,
        help="Negative comparisons per positive when --model pairlogit is used.",
    )
    parser.add_argument("--lgbm-estimators", type=int, default=500, help="Number of trees for --model lgbm_ranker.")
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.035, help="Learning rate for --model lgbm_ranker.")
    parser.add_argument("--lgbm-num-leaves", type=int, default=63, help="Tree leaves for --model lgbm_ranker.")
    parser.add_argument("--lgbm-min-child-samples", type=int, default=30, help="Minimum leaf samples for --model lgbm_ranker.")
    parser.add_argument("--lgbm-reg-lambda", type=float, default=3.0, help="L2 regularization for --model lgbm_ranker.")
    parser.add_argument("--lgbm-subsample", type=float, default=0.85, help="Row subsample for --model lgbm_ranker.")
    parser.add_argument("--lgbm-colsample-bytree", type=float, default=0.85, help="Feature subsample for --model lgbm_ranker.")
    parser.add_argument(
        "--ranking-negatives-per-source",
        type=int,
        default=0,
        help="If >0, run a separate source-level hard ranking test with this many negatives per source.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_rng = random.Random(args.seed + 101)
    eval_rng = random.Random(args.seed + 202)
    hard_eval_rng = random.Random(args.seed + 303)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    member_csv, community_csv = ensure_edge_caches(args.data_dir, args.processed_dir)
    user_meta = read_user_metadata(args.data_dir)
    feed_likes = read_feed_like_counts(args.data_dir)
    user_edges = load_user_edges(member_csv)
    community_edges = load_community_edges(community_csv)

    train_graph = build_snapshot(user_edges, args.train_cutoff, args.embedding_dim, args.seed, args.temporal_features)
    eval_graph = build_snapshot(user_edges, args.eval_cutoff, args.embedding_dim, args.seed + 1, args.temporal_features)
    train_feeds = build_feed_snapshot(community_edges, args.train_cutoff, feed_likes)
    eval_feeds = build_feed_snapshot(community_edges, args.eval_cutoff, feed_likes)

    train_pos_all = positive_edges_in_window(user_edges, args.train_start, args.train_end)
    eval_pos_all = positive_edges_in_window(user_edges, args.eval_start, args.eval_end)
    train_pos = cap_pairs(train_pos_all, args.max_train_pos, train_rng)
    eval_pos = cap_pairs(eval_pos_all, args.max_eval_pos, eval_rng)

    log(f"Train positives: {len(train_pos):,} sampled from {len(train_pos_all):,}")
    log(f"Eval positives: {len(eval_pos):,} sampled from {len(eval_pos_all):,}")

    train_forbidden = any_edges_until(user_edges, args.train_end)
    eval_forbidden = any_edges_until(user_edges, args.eval_end)
    if args.train_mode == "ranking":
        train_pairs, train_y, train_example_types = sample_hard_ranking_candidates(
            train_rng,
            train_pos,
            train_graph,
            train_feeds,
            train_forbidden,
            args.train_ranking_negatives_per_source,
            args.train_candidate_difficulty,
        )
        train_neg_count = int((train_y == 0).sum())
        train_order = np.random.permutation(len(train_pairs))
        train_pairs = [train_pairs[i] for i in train_order]
        train_y = train_y[train_order]
        train_example_types = [train_example_types[i] for i in train_order]
    else:
        train_neg, train_neg_types = build_negative_set(
            args.negative_strategy, train_rng, train_pos, train_graph, train_feeds, train_forbidden, args.negative_ratio, "train"
        )
        train_pairs = train_pos + train_neg
        train_y = np.array([1] * len(train_pos) + [0] * len(train_neg), dtype=np.uint8)
        train_example_types = ["positive"] * len(train_pos) + train_neg_types
        train_neg_count = len(train_neg)
        train_order = np.random.permutation(len(train_pairs))
        train_pairs = [train_pairs[i] for i in train_order]
        train_y = train_y[train_order]
        train_example_types = [train_example_types[i] for i in train_order]

    eval_neg, eval_neg_types = build_negative_set(
        args.negative_strategy, eval_rng, eval_pos, eval_graph, eval_feeds, eval_forbidden, args.negative_ratio, "eval"
    )

    eval_pairs = eval_pos + eval_neg
    eval_y = np.array([1] * len(eval_pos) + [0] * len(eval_neg), dtype=np.uint8)
    eval_types = np.array(["positive"] * len(eval_pos) + eval_neg_types)
    train_sources = [u for u, _ in train_pairs]
    eval_sources = [u for u, _ in eval_pairs]

    X_train = build_features(train_pairs, train_graph, train_feeds, user_meta, "train features")
    X_eval = build_features(eval_pairs, eval_graph, eval_feeds, user_meta, "eval features")
    if args.source_normalized_features:
        X_train = add_source_normalized_features(X_train, train_sources)
        X_eval = add_source_normalized_features(X_eval, eval_sources)

    log(f"Training {args.model} model on {X_train.shape[0]:,} rows and {X_train.shape[1]:,} features")
    model = train_model(
        args.model,
        X_train,
        train_y,
        args.seed,
        sources=train_sources,
        pairwise_rank_negatives_per_positive=args.pairwise_rank_negatives_per_positive,
        lgbm_estimators=args.lgbm_estimators,
        lgbm_learning_rate=args.lgbm_learning_rate,
        lgbm_num_leaves=args.lgbm_num_leaves,
        lgbm_min_child_samples=args.lgbm_min_child_samples,
        lgbm_reg_lambda=args.lgbm_reg_lambda,
        lgbm_subsample=args.lgbm_subsample,
        lgbm_colsample_bytree=args.lgbm_colsample_bytree,
    )
    eval_score = model_scores(model, X_eval)

    bucket_metrics: list[dict[str, float | int | str]] = []
    for negative_type in sorted(set(eval_neg_types)):
        mask = (eval_y == 1) | (eval_types == negative_type)
        bucket_metrics.append(
            {
                "negative_type": negative_type,
                "positive_count": int((eval_y[mask] == 1).sum()),
                "negative_count": int((eval_types == negative_type).sum()),
                "roc_auc": round(float(roc_auc_score(eval_y[mask], eval_score[mask])), 6),
                "average_precision": round(float(average_precision_score(eval_y[mask], eval_score[mask])), 6),
            }
        )

    metrics: dict[str, float | int | str] = {
        "model": args.model,
        "train_mode": args.train_mode,
        "negative_ratio": args.negative_ratio,
        "negative_strategy": args.negative_strategy,
        "train_ranking_negatives_per_source": args.train_ranking_negatives_per_source if args.train_mode == "ranking" else 0,
        "train_candidate_difficulty": args.train_candidate_difficulty if args.train_mode == "ranking" else "",
        "eval_candidate_difficulty": args.eval_candidate_difficulty,
        "temporal_features": bool(args.temporal_features),
        "source_normalized_features": bool(args.source_normalized_features),
        "pairwise_rank_negatives_per_positive": args.pairwise_rank_negatives_per_positive if args.model == "pairlogit" else 0,
        "lgbm_estimators": args.lgbm_estimators if args.model == "lgbm_ranker" else 0,
        "lgbm_learning_rate": args.lgbm_learning_rate if args.model == "lgbm_ranker" else 0,
        "lgbm_num_leaves": args.lgbm_num_leaves if args.model == "lgbm_ranker" else 0,
        "lgbm_min_child_samples": args.lgbm_min_child_samples if args.model == "lgbm_ranker" else 0,
        "lgbm_reg_lambda": args.lgbm_reg_lambda if args.model == "lgbm_ranker" else 0,
        "lgbm_subsample": args.lgbm_subsample if args.model == "lgbm_ranker" else 0,
        "lgbm_colsample_bytree": args.lgbm_colsample_bytree if args.model == "lgbm_ranker" else 0,
        "embedding_dim": args.embedding_dim,
        "train_positive_edges_available": len(train_pos_all),
        "train_positive_edges_used": len(train_pos),
        "train_negative_edges_used": train_neg_count,
        "train_rows_used": len(train_pairs),
        "eval_positive_edges_available": len(eval_pos_all),
        "eval_positive_edges_used": len(eval_pos),
        "eval_negative_edges_used": len(eval_neg),
        "feature_count": X_train.shape[1],
        "roc_auc": round(float(roc_auc_score(eval_y, eval_score)), 6),
        "average_precision": round(float(average_precision_score(eval_y, eval_score)), 6),
    }

    feature_imp = feature_importance(model, list(X_train.columns))
    feature_imp.to_csv(args.output_dir / "feature_importance.csv", index=False)
    pd.DataFrame(bucket_metrics).to_csv(args.output_dir / "metrics_by_negative_type.csv", index=False)

    predictions = pd.DataFrame(
        {
            "source": [u for u, _ in eval_pairs],
            "target": [v for _, v in eval_pairs],
            "label": eval_y,
            "example_type": eval_types,
            "score": eval_score,
            "rank_score": rank01(eval_score),
        }
    )
    ranking_summary, ranking_by_source = source_ranking_metrics(predictions)
    metrics.update(ranking_summary)
    ranking_by_source.to_csv(args.output_dir / "ranking_metrics_by_source.csv", index=False)
    predictions.to_csv(args.output_dir / "eval_predictions.csv", index=False)

    hard_ranking_summary: dict[str, float | int] | None = None
    if args.ranking_negatives_per_source > 0:
        hard_pairs, hard_y, hard_types = sample_hard_ranking_candidates(
            hard_eval_rng,
            eval_pos,
            eval_graph,
            eval_feeds,
            eval_forbidden,
            args.ranking_negatives_per_source,
            args.eval_candidate_difficulty,
        )
        X_hard_rank = build_features(hard_pairs, eval_graph, eval_feeds, user_meta, "hard ranking features")
        if args.source_normalized_features:
            X_hard_rank = add_source_normalized_features(X_hard_rank, [u for u, _ in hard_pairs])
        hard_score = model_scores(model, X_hard_rank)
        hard_predictions = pd.DataFrame(
            {
                "source": [u for u, _ in hard_pairs],
                "target": [v for _, v in hard_pairs],
                "label": hard_y,
                "example_type": hard_types,
                "score": hard_score,
                "rank_score": rank01(hard_score),
            }
        )
        hard_ranking_summary, hard_ranking_by_source = source_ranking_metrics(hard_predictions)
        hard_ranking_summary = {
            f"hard_{key}": value for key, value in hard_ranking_summary.items()
        }
        hard_ranking_summary["hard_candidate_rows"] = int(len(hard_predictions))
        hard_ranking_summary["hard_negatives_per_source_requested"] = int(args.ranking_negatives_per_source)
        hard_ranking_summary["hard_candidate_difficulty"] = args.eval_candidate_difficulty
        metrics.update(hard_ranking_summary)
        hard_ranking_by_source.to_csv(args.output_dir / "hard_ranking_metrics_by_source.csv", index=False)
        hard_predictions.to_csv(args.output_dir / "hard_ranking_predictions.csv", index=False)

    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_summary(args.output_dir, args, metrics, bucket_metrics, ranking_summary, hard_ranking_summary, feature_imp)

    log(f"ROC AUC={metrics['roc_auc']} AP={metrics['average_precision']}")
    log(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
