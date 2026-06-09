# -*- coding: utf-8 -*-
"""
Hybrid-Consensus Hypergraph rebuilding utilities (configurable)
---------------------------------------------------------------
This module provides a robust dynamic hypergraph rebuild based on:
- multi-scale mutual-kNN (local geometry)
- community hyperedges from soft assignments U (global semantics)
- TF‑IDF-like incidence weighting to de-emphasize hubs
- previous-epoch key-edge retention
- de-duplication by member sets

⚙️ Configuration
---------------
There is a global, mutable config object `HYBRID_CFG`. You can:
    from hypergraph.dynamic import set_hybrid_config
    set_hybrid_config(
        k_list=[8,15,30], use_tfidf=True,
        u_top_pct=0.20, u_gamma=1.5, u_min_size=10, u_max_size=512
    )

Then call `rebuild_hypergraph_hybrid(...)` with minimal arguments. Any explicit
function arguments override the global config.

Primary entry points:
    rebuild_hypergraph_hybrid(X_embed, U, ...)
    rebuild_hypergraph(X_embed, k, ...)
    select_key_edge_indices(H, topk)
"""
from __future__ import annotations
from dataclasses import dataclass, replace as _dc_replace
from typing import List, Optional, Tuple
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

# -----------------------------
# Global configuration (mutable)
# -----------------------------
@dataclass(frozen=True)
class HybridHGConfig:
    # multi-scale mutual-k list
    k_list: List[int] = (8, 15, 30)
    # weight kNN incidence with TF‑IDF style to reduce hub influence
    use_tfidf: bool = True
    # community edges from U: selection & weighting
    u_top_pct: float = 0.20
    u_gamma: float = 1.5
    u_min_size: int = 10
    u_max_size: int = 512
    # neighbor settings
    metric: str = "cosine"
    include_center: bool = True

# default config (can be overridden via set_hybrid_config)
HYBRID_CFG: HybridHGConfig = HybridHGConfig()

def set_hybrid_config(**kwargs) -> None:
    """Update the global HYBRID_CFG partially via keyword args.
    Example:
        set_hybrid_config(k_list=[8,15,30], use_tfidf=True, u_top_pct=0.2)
    """
    global HYBRID_CFG
    cur = HYBRID_CFG
    # Build a dict of current fields and update
    fields = {f.name for f in HybridHGConfig.__dataclass_fields__.values()}
    upd = {}
    for k, v in kwargs.items():
        if k in fields:
            upd[k] = v
        else:
            raise ValueError(f"Unknown HybridHGConfig field: {k}")
    HYBRID_CFG = _dc_replace(cur, **upd)


# -----------------------------
# Base helpers (compatibility)
# -----------------------------

def _incidence(n_nodes: int, edges: List[List[int]]) -> sp.csr_matrix:
    rows, cols = [], []
    for e, vs in enumerate(edges):
        rows.extend(vs)
        cols.extend([e] * len(vs))
    data = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_nodes, len(edges)))


def _select_key_edges(H_prev: sp.csr_matrix, topk: int = 5000) -> np.ndarray:
    sizes = np.asarray(H_prev.sum(axis=0)).ravel()
    order = np.argsort(-sizes)
    return order[: min(topk, H_prev.shape[1])]


def _dedup_by_members(H: sp.csr_matrix) -> sp.csr_matrix:
    Hc = H.tocsc()
    keys = []
    for e in range(Hc.shape[1]):
        s, t = Hc.indptr[e], Hc.indptr[e + 1]
        members = tuple(Hc.indices[s:t])
        keys.append(members)
    uniq, inv = np.unique(np.array(keys, dtype=object), return_index=True)
    keep_cols = np.sort(inv)
    return H[:, keep_cols].tocsr()


# -----------------------------
# kNN family (robust variants)
# -----------------------------

def _knn_idx(X: np.ndarray, k_eff: int, metric: str) -> np.ndarray:
    # Use brute + cosine for determinism & compatibility
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric=metric, algorithm="brute").fit(X)
    _, idx = nbrs.kneighbors(X)
    return idx  # (N, k_eff)


def _knn_edges(X: np.ndarray, k: int, include_center: bool = True, metric: str = "cosine") -> List[List[int]]:
    n = X.shape[0]
    k_eff = min(k + (1 if include_center else 0), max(1, n))
    idx = _knn_idx(X, k_eff, metric)
    edges = []
    for i in range(n):
        neigh = idx[i].tolist()
        if include_center:
            if i not in neigh:
                neigh = [i] + neigh[:-1]
            neigh = neigh[: k + 1]
        else:
            neigh = [j for j in neigh if j != i][:k]
        edges.append(neigh)
    return edges


def _mutual_filter(idx: np.ndarray) -> List[List[int]]:
    n, _ = idx.shape
    inv = [set() for _ in range(n)]
    for i in range(n):
        for j in idx[i]:
            inv[j].add(i)
    out = []
    for i in range(n):
        neigh = [j for j in idx[i].tolist() if i in inv[j]]
        out.append(neigh)
    return out


def _knn_edges_mutual(X: np.ndarray, k: int, include_center: bool = True, metric: str = "cosine") -> List[List[int]]:
    n = X.shape[0]
    k_eff = min(k + (1 if include_center else 0), max(1, n))
    idx = _knn_idx(X, k_eff, metric)
    mut = _mutual_filter(idx)
    edges = []
    cap = k + (1 if include_center else 0)
    for i, neigh in enumerate(mut):
        if include_center and i not in neigh:
            neigh = [i] + neigh
        edges.append(neigh[:cap])
    return edges


# ---------------------------------
# Weighted incidence (TF‑IDF style)
# ---------------------------------

def _incidence_weighted(
    n_nodes: int,
    edges: List[List[int]],
    node_deg: Optional[np.ndarray] = None,
    deg_cap: int = 128,
) -> sp.csr_matrix:
    rows, cols, data = [], [], []
    if node_deg is None:
        node_deg = np.zeros(n_nodes, dtype=np.int32)
        for vs in edges:
            for v in set(vs):
                node_deg[v] += 1
    col_id = 0
    for vs in edges:
        vs = vs[:deg_cap]
        for v in vs:
            w = 1.0 / np.log1p(max(1, int(node_deg[v])))
            rows.append(v)
            cols.append(col_id)
            data.append(w)
        col_id += 1
    return sp.csr_matrix((np.asarray(data, np.float32), (rows, cols)), shape=(n_nodes, col_id))


# ----------------------------------
# Community hyperedges from soft U
# ----------------------------------

def hyperedges_from_U(
    U: np.ndarray,
    top_pct: Optional[float] = None,
    gamma: Optional[float] = None,
    min_size: Optional[int] = None,
    max_size: Optional[int] = None,
) -> sp.csr_matrix:
    """Build weighted community hyperedges from soft cluster matrix U (N,K).
    Each cluster k yields one hyperedge with members chosen by top percentile.
    Node weights inside an edge are proportional to U_ik**gamma and normalized.

    Any None argument falls back to HYBRID_CFG values.
    """
    cfg = HYBRID_CFG
    top_pct = cfg.u_top_pct if top_pct is None else top_pct
    gamma = cfg.u_gamma if gamma is None else gamma
    min_size = cfg.u_min_size if min_size is None else min_size
    max_size = cfg.u_max_size if max_size is None else max_size

    N, K = U.shape
    rows, cols, data = [], [], []
    for k in range(K):
        col = U[:, k]
        thr = np.quantile(col, 1.0 - top_pct)
        idx = np.where(col >= thr)[0]
        if idx.size < min_size:
            continue
        if idx.size > max_size:
            idx = idx[np.argsort(-col[idx])[:max_size]]
        w = np.power(col[idx], gamma)
        s = float(w.sum()) if w.sum() > 0 else 1.0
        w = (w / s).astype(np.float32)
        rows.extend(idx.tolist())
        cols.extend([k] * idx.size)
        data.extend(w.tolist())
    if len(cols) == 0:
        return sp.csr_matrix((U.shape[0], 0), dtype=np.float32)
    return sp.csr_matrix((np.asarray(data, np.float32), (rows, cols)), shape=(U.shape[0], max(cols) + 1), dtype=np.float32)


# ----------------------------------
# Original simple rebuild (kept)
# ----------------------------------

def rebuild_hypergraph(
    X_embed: np.ndarray,
    k: int = 15,
    H_prev: Optional[sp.csr_matrix] = None,
    keep_topk_prev: int = 5000,
    metric: str = "cosine",
    include_center: bool = True,
) -> sp.csr_matrix:
    n = X_embed.shape[0]
    edges = _knn_edges(X_embed, k=k, include_center=include_center, metric=metric)
    H_new = _incidence(n, edges)
    if H_prev is not None and H_prev.shape[1] > 0 and keep_topk_prev > 0:
        key_idx = _select_key_edges(H_prev, topk=keep_topk_prev)
        H_key = H_prev[:, key_idx]
        H_new = sp.hstack([H_key, H_new]).tocsr()
    H_new = _dedup_by_members(H_new)
    return H_new


def select_key_edge_indices(H: sp.csr_matrix, topk: int) -> np.ndarray:
    return _select_key_edges(H, topk=topk)


# ----------------------------------
# Hybrid-Consensus rebuild (config-aware)
# ----------------------------------

def rebuild_hypergraph_hybrid(
    X_embed: np.ndarray,
    U: Optional[np.ndarray],
    k_list: Optional[List[int]] = None,
    H_prev: Optional[sp.csr_matrix] = None,
    keep_topk_prev: int = 5000,
    metric: Optional[str] = None,
    include_center: Optional[bool] = None,
    beta_comm: float = 0.0,
    use_tfidf: Optional[bool] = None,
) -> sp.csr_matrix:
    """Hybrid-Consensus hypergraph (config-aware):
    - multi-scale mutual-kNN edges for local geometry
    - optional community edges from U (weighted by beta_comm)
    - keep top-K previous edges
    - de-duplicate by members

    Any None argument falls back to HYBRID_CFG values.
    """
    cfg = HYBRID_CFG
    k_list = list(cfg.k_list) if k_list is None else list(k_list)
    metric = cfg.metric if metric is None else metric
    include_center = cfg.include_center if include_center is None else include_center
    use_tfidf = cfg.use_tfidf if use_tfidf is None else use_tfidf

    n = X_embed.shape[0]

    # 1) multi-scale mutual-kNN
    all_edges: List[List[int]] = []
    for k in k_list:
        all_edges.extend(_knn_edges_mutual(X_embed, k=k, include_center=include_center, metric=metric))

    # 2) weighted incidence for kNN part
    H_knn = _incidence_weighted(n, all_edges) if use_tfidf else _incidence(n, all_edges)

    # 3) community edges from U (weighted)
    if (U is not None) and (beta_comm > 0.0):
        H_comm = hyperedges_from_U(U)  # uses HYBRID_CFG defaults
        if H_comm.shape[1] > 0:
            H_comm = H_comm * float(beta_comm)
            H_new = sp.hstack([H_knn, H_comm]).tocsr()
        else:
            H_new = H_knn
    else:
        H_new = H_knn

    # 4) keep previous key edges (size-based; swap for stability/Jaccard if desired)
    if H_prev is not None and H_prev.shape[1] > 0 and keep_topk_prev > 0:
        key_idx = _select_key_edges(H_prev, topk=keep_topk_prev)
        H_new = sp.hstack([H_prev[:, key_idx], H_new]).tocsr()

    # 5) de-duplicate
    return _dedup_by_members(H_new)
