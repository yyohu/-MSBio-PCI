# node_edge_attention.py
# -*- coding: utf-8 -*-
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import scipy.sparse as sp

__all__ = [
    "scipy_csr_to_torch_coo",
    "NodeEdgeSelfAttention",
    "StackedNodeEdgeAttention",
]

# ========== utils ==========

def scipy_csr_to_torch_coo(H: sp.csr_matrix, device=None) -> torch.Tensor:
    """SciPy CSR -> torch.sparse_coo_tensor（coalesce 后返回, float32 值）"""
    H = H.tocoo()
    idx_np = np.vstack([H.row, H.col]).astype(np.int64, copy=False)   # [2, nnz]
    val_np = H.data.astype(np.float32, copy=False)                    # [nnz]
    idx = torch.from_numpy(idx_np).to(device)
    val = torch.from_numpy(val_np).to(device)
    return torch.sparse_coo_tensor(idx, val, size=H.shape, device=device).coalesce()


# ========== layers ==========

class NodeEdgeSelfAttention(nn.Module):
    """
    柔性多头的 Node–Edge Self-Attention（无损：attention 全程 FP32）
    - 不要求 dim % num_heads == 0
    - 运行时懒对齐到 attn_dim
    - 采用“流式三遍 + 2D 砖块化（nnz × 通道）”，并带 OOM 自适应退让
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        nnz_chunk: int = 1000,     # 很保守，先保命；确认稳定后可调大（如 2k/4k/8k）
        feat_tile: int = 4,        # 通道砖块（4/8/16），越小越稳
        adaptive_chunk: bool = True
    ):
        super().__init__()
        self.h = int(num_heads)
        self.dk = int(np.ceil(dim / self.h))
        self.attn_dim = int(self.dk * self.h)       # >= dim
        self.in_dim = int(dim)

        self.in_proj_nodes = nn.Identity() if self.attn_dim == self.in_dim else nn.Linear(self.in_dim, self.attn_dim, bias=False)
        self.in_proj_edges = nn.Identity() if self.attn_dim == self.in_dim else nn.Linear(self.in_dim, self.attn_dim, bias=False)

        self.Wq = nn.Linear(self.attn_dim, self.attn_dim, bias=False)
        self.Wk = nn.Linear(self.attn_dim, self.attn_dim, bias=False)
        self.Wv = nn.Linear(self.attn_dim, self.attn_dim, bias=False)

        self.proj_edge = nn.Linear(self.attn_dim, self.in_dim)
        self.proj_node = nn.Linear(self.attn_dim, self.in_dim)

        self.dropout = nn.Dropout(dropout)

        # 运行时修正到 attn_dim 的线性层懒创建
        self._fix_nodes: Optional[nn.Linear] = None
        self._fix_edges: Optional[nn.Linear] = None

        # 分块参数
        self.user_nnz_chunk = int(max(100, nnz_chunk))
        self.feat_tile = int(max(1, feat_tile))
        self.adaptive_chunk = bool(adaptive_chunk)

        # H 的缓存（避免重复构造 indices 引发峰值）
        self._H_cache_key: Optional[Tuple[int, Tuple[int, int]]] = None
        self._H_rows: Optional[torch.Tensor] = None
        self._H_cols: Optional[torch.Tensor] = None
        self._H_shape: Optional[Tuple[int, int]] = None
        self._H_sparse: Optional[torch.Tensor] = None

    # ---------- helpers ----------

    def _ensure_attn_dim(self, x: torch.Tensor, kind: str) -> torch.Tensor:
        """若 x 的最后一维 ≠ self.attn_dim，懒创建 Linear 修正到 attn_dim。"""
        last = x.size(-1)
        if last == self.attn_dim:
            return x
        fix = getattr(self, f"_fix_{kind}")
        if (fix is None) or (getattr(fix, "in_features", None) != last):
            fix = nn.Linear(last, self.attn_dim, bias=False).to(x.device, dtype=x.dtype)
            setattr(self, f"_fix_{kind}", fix)
        return fix(x)

    @torch.no_grad()
    def init_edge_from_nodes(self, node_x: torch.Tensor, H) -> torch.Tensor:
        """若没有初始 edge_x，可用 H^T * node_x / |e| 初始化。返回 [E, D]"""
        if isinstance(H, torch.Tensor) and H.is_sparse:
            H_coo = H.coalesce()
        else:
            H_coo = scipy_csr_to_torch_coo(H, device=node_x.device)
        N, E = H_coo.size()
        rows, cols = H_coo.indices()
        rows = rows.to(torch.long); cols = cols.to(torch.long)
        deg_e = torch.sparse.sum(H_coo, dim=0).to_dense().clamp_min_(1.0).to(node_x.dtype)  # [E]
        edge_sum = torch.zeros(E, node_x.size(1), device=node_x.device, dtype=node_x.dtype)
        edge_sum.index_add_(0, cols, node_x.index_select(0, rows))
        return edge_sum / deg_e.unsqueeze(-1)

    def _prepare_H(self, H, device) -> Tuple[torch.Tensor, torch.Tensor, int, int, torch.Tensor]:
        """
        返回 rows, cols, N, E, H_coo（coalesced）
        - 同一个 H 对象（id 不变）时走缓存，避免重复构造引发峰值
        """
        cache_key = (id(H), getattr(H, "shape", None))
        if cache_key == self._H_cache_key and self._H_rows is not None:
            rows = self._H_rows; cols = self._H_cols
            N, E = self._H_shape
            H_coo = self._H_sparse
            return rows, cols, N, E, H_coo

        if isinstance(H, torch.Tensor) and H.is_sparse:
            H_coo = H.coalesce().to(device)
        else:
            H_coo = scipy_csr_to_torch_coo(H, device=device)

        N, E = H_coo.size()
        rows, cols = H_coo.indices()
        rows = rows.to(torch.long); cols = cols.to(torch.long)

        # 缓存
        self._H_cache_key = cache_key
        self._H_rows, self._H_cols = rows, cols
        self._H_shape = (N, E)
        self._H_sparse = H_coo
        return rows, cols, N, E, H_coo

    def _memory_aware_nnz_chunk(self, dk_i: int, safety_ratio: float = 0.6) -> int:
        """
        基于当前可用显存粗略估计安全的 nnz 分块。
        峰值近似：两次 index_select 张量 + 若干向量，≈ nnz * dk_i * 4B * 2
        """
        nnz_chunk = self.user_nnz_chunk
        if not self.adaptive_chunk or not torch.cuda.is_available():
            return nnz_chunk

        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            # 预留一半给其它张量/碎片；再乘安全系数
            usable = int(free_bytes * safety_ratio * 0.5)
            if usable <= 0:
                return max(500, min(nnz_chunk, 2000))
            per_elem = dk_i * 4 * 2  # q_tile + k_tile (FP32)
            est = max(500, usable // per_elem)
            return int(max(500, min(est, nnz_chunk)))
        except Exception:
            return nnz_chunk

    # ---------- forward ----------

    def forward(self, node_x: torch.Tensor, edge_x: torch.Tensor, H) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1) 稀疏 H/indices（可能复用缓存）
        rows, cols, N, E, H_coo = self._prepare_H(H, device=node_x.device)

        # 若 edge_x 行数 != E，则按 H 重建一次，且对齐 dtype
        if edge_x.size(0) != E:
            with torch.no_grad():
                edge_x = self.init_edge_from_nodes(node_x, H).to(node_x.dtype)

        # 2) 投影到 attn_dim，并在运行时确保对齐
        node_xp = self._ensure_attn_dim(self.in_proj_nodes(node_x), "nodes")   # [N, attn_dim]
        edge_xp = self._ensure_attn_dim(self.in_proj_edges(edge_x), "edges")   # [E, attn_dim]

        # 3) 计算 Q/K/V（在 FP32 里算 attention，避免半精度溢出）
        x_dtype = node_x.dtype
        node_xp32 = node_xp.to(torch.float32)
        edge_xp32 = edge_xp.to(torch.float32)
        Qf = self.Wq(edge_xp32)      # [E, attn_dim]  FP32
        Kf = self.Wk(node_xp32)      # [N, attn_dim]  FP32
        Vf = self.Wv(node_xp32)      # [N, attn_dim]  FP32

        # 4) 将最后一维分成 h 个子块（每块尺寸可不等）
        Q_chunks = torch.tensor_split(Qf, self.h, dim=-1)   # list of [E, dk_i]
        K_chunks = torch.tensor_split(Kf, self.h, dim=-1)   # list of [N, dk_i]
        V_chunks = torch.tensor_split(Vf, self.h, dim=-1)   # list of [N, dk_i]

        # 5) 逐 head 计算注意力（FP32），采用“流式三遍 + 2D 砖块化 + OOM 退让重试”
        edge_msg32 = torch.zeros(E, self.attn_dim, device=node_x.device, dtype=torch.float32)
        node_msg32 = torch.zeros(N, self.attn_dim, device=node_x.device, dtype=torch.float32)

        def _nnz_chunks(rows_t, cols_t, chunk: int):
            L = rows_t.numel()
            for s in range(0, L, chunk):
                e = min(s + chunk, L)
                yield s, e, rows_t[s:e], cols_t[s:e]

        offset = 0
        for q_i, k_i, v_i in zip(Q_chunks, K_chunks, V_chunks):
            dk_i = q_i.size(-1)
            nnz_chunk = self._memory_aware_nnz_chunk(dk_i)
            ft = max(1, self.feat_tile if self.feat_tile > 0 else dk_i)

            while True:
                try:
                    # --- pass-1: per-edge max(scores)
                    max_per_edge = torch.full((E,), -1e9, device=node_x.device, dtype=torch.float32)
                    for _, _, r_sub, c_sub in _nnz_chunks(rows, cols, nnz_chunk):
                        len_sub = r_sub.numel()
                        scores_sub = torch.zeros(len_sub, device=node_x.device, dtype=torch.float32)
                        for t0 in range(0, dk_i, ft):
                            t1 = min(t0 + ft, dk_i)
                            q_tile = q_i[:, t0:t1].index_select(0, c_sub)   # [len_sub, ft]
                            k_tile = k_i[:, t0:t1].index_select(0, r_sub)   # [len_sub, ft]
                            scores_sub += (q_tile * k_tile).sum(-1)
                            del q_tile, k_tile
                        scores_sub /= (dk_i ** 0.5)
                        max_per_edge.index_reduce_(0, c_sub, scores_sub, reduce='amax', include_self=True)
                        del scores_sub

                    # --- pass-2: per-edge denom = sum(exp(scores - max))
                    denom = torch.zeros(E, device=node_x.device, dtype=torch.float32)
                    for _, _, r_sub, c_sub in _nnz_chunks(rows, cols, nnz_chunk):
                        len_sub = r_sub.numel()
                        scores_sub = torch.zeros(len_sub, device=node_x.device, dtype=torch.float32)
                        for t0 in range(0, dk_i, ft):
                            t1 = min(t0 + ft, dk_i)
                            q_tile = q_i[:, t0:t1].index_select(0, c_sub)
                            k_tile = k_i[:, t0:t1].index_select(0, r_sub)
                            scores_sub += (q_tile * k_tile).sum(-1)
                            del q_tile, k_tile
                        scores_sub /= (dk_i ** 0.5)
                        shifted = torch.clamp(scores_sub - max_per_edge.index_select(0, c_sub), min=-80.0, max=80.0)
                        exp_sub = torch.exp(shifted)
                        denom.index_add_(0, c_sub, exp_sub)
                        del scores_sub, shifted, exp_sub

                    # --- pass-3a: 计算 edge_part（一次构成，避免反复读取）
                    edge_part = torch.zeros(E, dk_i, device=node_x.device, dtype=torch.float32)
                    for _, _, r_sub, c_sub in _nnz_chunks(rows, cols, nnz_chunk):
                        len_sub = r_sub.numel()
                        # 先得到 attn_sub（标量）
                        scores_sub = torch.zeros(len_sub, device=node_x.device, dtype=torch.float32)
                        for t0 in range(0, dk_i, ft):
                            t1 = min(t0 + ft, dk_i)
                            q_tile = q_i[:, t0:t1].index_select(0, c_sub)
                            k_tile = k_i[:, t0:t1].index_select(0, r_sub)
                            scores_sub += (q_tile * k_tile).sum(-1)
                            del q_tile, k_tile
                        scores_sub /= (dk_i ** 0.5)
                        shifted = torch.clamp(scores_sub - max_per_edge.index_select(0, c_sub), min=-80.0, max=80.0)
                        exp_sub = torch.exp(shifted)
                        attn_sub = self.dropout(exp_sub / (denom.index_select(0, c_sub) + 1e-9))  # [len_sub]
                        del scores_sub, shifted, exp_sub

                        # 再分特征砖块写入 edge_part
                        for t0 in range(0, dk_i, ft):
                            t1 = min(t0 + ft, dk_i)
                            v_tile = v_i[:, t0:t1].index_select(0, r_sub)    # [len_sub, ft]
                            edge_part[:, t0:t1].index_add_(0, c_sub, attn_sub.unsqueeze(-1) * v_tile)
                            del v_tile
                        del attn_sub

                    # --- pass-3b: 用已完成的 edge_part 回传到节点
                    node_part = torch.zeros(N, dk_i, device=node_x.device, dtype=torch.float32)
                    for _, _, r_sub, c_sub in _nnz_chunks(rows, cols, nnz_chunk):
                        node_part.index_add_(0, r_sub, edge_part.index_select(0, c_sub))

                    # 写回缓存
                    edge_msg32[:, offset:offset+dk_i] = edge_part
                    node_msg32[:, offset:offset+dk_i] = node_part
                    break  # 成功则跳出当前 head 的重试循环

                except RuntimeError as e:
                    if "CUDA out of memory" not in str(e):
                        raise
                    # —— OOM 退让：清缓存并缩小块大小后重试 ——
                    torch.cuda.empty_cache()
                    if nnz_chunk > 500:
                        nnz_chunk = max(500, nnz_chunk // 2)
                        continue
                    if ft > 2:
                        ft = max(2, ft // 2)
                        continue
                    # 已经非常小仍 OOM，只能把异常抛出
                    raise

            offset += dk_i

        # 节点度归一 + 残差 + 投回原维
        deg_v = torch.sparse.sum(H_coo, dim=1).to_dense().clamp_min_(1.0).to(torch.float32)  # [N]
        node_msg32 = node_msg32 / deg_v.unsqueeze(-1)

        # 数值守卫：清理 NaN/Inf，并裁剪到合理范围，再回到原 dtype
        edge_msg32 = torch.nan_to_num(edge_msg32, nan=0.0, posinf=1e6, neginf=-1e6).clamp_(-1e6, 1e6)
        node_msg32 = torch.nan_to_num(node_msg32, nan=0.0, posinf=1e6, neginf=-1e6).clamp_(-1e6, 1e6)

        edge_msg = edge_msg32.to(x_dtype)
        node_msg = node_msg32.to(x_dtype)

        # 线性层输入裁剪，避免 Addmm 极值导致 NaN
        edge_in = torch.clamp(edge_msg + edge_xp, -1e4, 1e4)
        node_in = torch.clamp(node_msg + node_xp, -1e4, 1e4)

        edge_new = self.proj_edge(edge_in)   # [E, in_dim]
        node_new = self.proj_node(node_in)   # [N, in_dim]
        return node_new, edge_new


class StackedNodeEdgeAttention(nn.Module):
    """多层堆叠的节点–超边自注意力（支持梯度检查点）"""
    def __init__(
        self,
        dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        nnz_chunk: int = 1000,
        feat_tile: int = 4,
        adaptive_chunk: bool = True,
        use_checkpoint: bool = True
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            NodeEdgeSelfAttention(dim, num_heads, dropout,
                                  nnz_chunk=nnz_chunk, feat_tile=feat_tile, adaptive_chunk=adaptive_chunk)
            for _ in range(num_layers)
        ])
        self.use_checkpoint = bool(use_checkpoint)

    def forward(self, node_x: torch.Tensor, edge_x: torch.Tensor, H):
        if not self.use_checkpoint:
            for layer in self.layers:
                node_x, edge_x = layer(node_x, edge_x, H)
            return node_x, edge_x

        from torch.utils.checkpoint import checkpoint
        for layer in self.layers:
            # 只对 (n, e) 做 checkpoint；H 作为闭包常量捕获，避免被当作需要保存的张量
            node_x, edge_x = checkpoint(lambda n, e: layer(n, e, H), node_x, edge_x)
        return node_x, edge_x
