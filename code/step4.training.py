# training/train_unsup_chaifengo.py
# -*- coding: utf-8 -*-
import os
from typing import Optional, Tuple, List, Dict
import copy
import math
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

# ================= 路径与构建选项 =================
H_NPZ        = r"E:\阳先粲\10.19\result\BIOGRID\merged_H.npz"            # 主超图 (CSR)
NODE_NPY     = r"E:\阳先粲\10.19\result\BIOGRID\node_features.npy"       # 通用节点特征 [N,D]
EDGE_NPY     = r""  # 可选：初始超边特征（将由本脚本自动重建/覆盖以匹配 H）
NODE_ID_TSV  = r"E:\阳先粲\10.19\result\BIOGRID\node_index.tsv"          # 节点ID（或只含一列 id）
EDGE_LIST_TXT= r"E:\阳先粲\10.19\result\BIOGRID\merged_edges.txt"
OUT_DIR      = r"E:\阳先粲\10.19\result\BIOGRID\outputs_2modal_plus-512-ppi-go-1"

# 仅有 TXT 时自动构建
BUILD_FROM_TXT   = True
RAW_NODE_EMB_TXT = r"E:\阳先粲\10.19\human\BIOGRID\build_hypergraph\BIOGRID_embeddings_512d.txt"
RAW_HYPERGRAPH_TXT = r"E:\阳先粲\10.19\human\BIOGRID\build_hypergraph\BIOGRID_hypergraph_初级.txt"

# 缺失节点特征的填补策略：["zero", "copy_main"]
MISSING_FILL = "zero"

# --- 仅使用 GO 的三大类别 ---
USE_MULTI_MODAL = True
MODALITIES: List[str] = ["go_bp", "go_mf", "go_cc"]

H_MM_PATH: Dict[str, str] = {
    "go_bp": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\out_knn_hypergraphs\H_bp_csr.npz",
    "go_mf": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\out_knn_hypergraphs\H_mf_csr.npz",
    "go_cc": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\out_knn_hypergraphs\H_cc_csr.npz",
}

# ✅ 支持 .npy / .csv / .tsv / .txt
X_MM_PATH: Dict[str, str] = {
    "go_bp": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\embeddings_BP.txt",
    "go_mf": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\embeddings_MF.txt",
    "go_cc": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\embeddings_CC.txt",
}

# ★★★ 每个 GO 子图的节点 ID TSV（强烈建议提供）
MODAL_NODE_ID_TSV: Dict[str, str] = {
    "go_bp": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\out_knn_hypergraphs\H_go_bp_node_index.tsv",
    "go_mf": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\out_knn_hypergraphs\H_go_mf_node_index.tsv",
    "go_cc": r"E:\阳先粲\10.19\human\BIOGRID\BIOGRID_go_embeddings_out_64\out_knn_hypergraphs\H_go_cc_node_index.tsv",
}

# ============== 边初始化与对比源 =================
EDGE_INIT_MODE      = "max"   # ["mean", "max", "attn", "mlp"]
EDGE_SAVE_INIT      = False   # 不保存边特征到磁盘
USE_EDGE_X_FOR_CONTRAST = False
EDGE_ENCODER_SEPARATE   = False

# ================= 训练超参 =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 200
HIDDEN_DIM = 512
NUM_LAYERS_VAE = 4
NUM_LAYERS_ATTN = 3
LR = 2e-4
WEIGHT_DECAY = 8e-4
GRAD_CLIP = 4.0

LAMBDA_VAE = 0.6
LAMBDA_STRUCT = 0.6
LAMBDA_CON_NODE = 0.6
LAMBDA_CON_EDGE = 0.0
TAU = 0.2

STRUCT_MODE = "hutch"
STRUCT_PROBES = 16

EDGE_DROPOUT = 0.15
FEAT_MASK = 0.15
NOISE_STD = 0.01

REBUILD_EVERY = 1
REBUILD_K = 15
KEEP_TOPK_PREV = 7000
REBUILD_START = 50

CONTRAST_NODE_BATCH = 2048  # 稍降一档，进一步稳内存
KEY_EDGES_TOPK = 8000

BETA_KL_MODE     = "linear_warmup"
BETA_KL_MAX      = 3.0
BETA_KL_WARMUP   = 30
WARMUP_CONTRAST_EPOCHS = 30
WARMUP_STRUCT_EPOCHS   = 40

EMA_MOMENTUM = 0.999

# === 开关 ===
USE_HYP_GNN = True
USE_CONTRAST = True

# === 多正样本：PPI 一次性对齐 BP/MF/CC ===
DUAL_VIEW_MODE = "ppi_vs_modal_multi"
DUAL_VIEW_MODALITIES = ["go_bp", "go_mf", "go_cc"]

# === 自适应权重 ===
AUTO_MODAL_WEIGHTS = True
MIN_WEIGHT_EPS = 1e-3
PRINT_WEIGHTS_EVERY = 1

# ============== 反塌缩设置（新增） ==============
ANTI_COLLAPSE = True  # [Anti-collapse] 总开关
VAR_LOSS_WEIGHT = 0.03  # [Anti-collapse] 方差正则权重（切空间）
COV_LOSS_WEIGHT = 0.01  # [Anti-collapse] 协方差去相关权重（切空间）
VAR_TARGET = 0.1        # [Anti-collapse] 每维最小标准差阈值（切空间）
EXPORT_JITTER = 1e-6    # [Anti-collapse] 导出时微抖动，避免精确 0
MIN_EXPORT_STD = 1e-4   # [Anti-collapse] 导出时若整体 std 过低，则与输入混合
EXPORT_MIX_RATIO = 0.25 # [Anti-collapse] 混合比例（与输入特征的标准化版本）

# ================= 导入模块 =================
from node_edge_attention import StackedNodeEdgeAttention, NodeEdgeSelfAttention, scipy_csr_to_torch_coo
from hyperbolic_vae import Curvature, HyperbolicEncoder, HyperbolicDecoder, logmap0, expmap0
from hyperbolic_vae import features_recon_loss, vae_kld
from hypergraph.dynamic_old import rebuild_hypergraph, select_key_edge_indices
from training.utils import make_optimizer, grad_clip, CurvatureEMA, l2_normalize_, SimpleLogger
from contrast.augment import make_two_views
from hyperbolic_gnn_layers import HyperbolicGraphConvolution

# AMP
try:
    from torch.amp import autocast, GradScaler
    AMP_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    AMP_DTYPE  = torch.float16 if AMP_DEVICE == "cuda" else torch.bfloat16
    AMP_DEVICE_KW = dict(device_type=AMP_DEVICE, dtype=AMP_DTYPE)
except Exception:
    from torch.cuda.amp import autocast, GradScaler
    AMP_DEVICE = "cuda"
    AMP_DTYPE  = torch.float16
    AMP_DEVICE_KW = {}

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# === HypGNN 超参 ===
HYP_GNN_DROPOUT = 0.1
HYP_GNN_USE_ATT = False
HYP_GNN_LOCAL_AGG = False

# ================== 小工具 ==================
def _set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _linear_ramp(epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0: return 1.0
    val = epoch / float(warmup_epochs)
    return float(min(1.0, max(0.0, val)))

def _beta_kl(epoch: int) -> float:
    if BETA_KL_MODE == "constant":
        return float(BETA_KL_MAX)
    elif BETA_KL_MODE == "linear_warmup":
        return BETA_KL_MAX * _linear_ramp(epoch, BETA_KL_WARMUP)
    elif BETA_KL_MODE == "cosine":
        t = min(1.0, epoch / float(BETA_KL_WARMUP))
        return BETA_KL_MAX * (1 - math.cos(math.pi * t)) * 0.5
    else:
        return float(BETA_KL_MAX)

# ---------- 读取节点 ID 顺序 ----------
def _load_node_id_list(tsv_path: str) -> Optional[List[str]]:
    if not tsv_path or not os.path.isfile(tsv_path):
        return None
    try:
        import pandas as pd
        df = pd.read_csv(tsv_path, sep="\t")
        for cand in ["protein_id", "id", "ID", "name", "protein", "gene", "uniprot"]:
            if cand in df.columns:
                return df[cand].astype(str).tolist()
        return df[df.columns[0]].astype(str).tolist()
    except Exception as e:
        print(f"[warn] 读取 {tsv_path} 失败: {e}")
        return None

def _load_master_ids() -> List[str]:
    ids = _load_node_id_list(NODE_ID_TSV)
    assert ids is not None, f"主节点 ID 列表缺失: {NODE_ID_TSV}"
    return ids

# ---------- 通用特征加载 ----------
def _load_matrix_any(path: str, n_expected: int, D_ref_hint: Optional[int] = None) -> torch.Tensor:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        X = np.load(path).astype(np.float32)
        assert X.shape[0] == n_expected, f"{path} 行数 {X.shape[0]} != 期望 {n_expected}"
        return torch.from_numpy(X).to(DEVICE)
    try:
        import pandas as pd
        if ext in [".csv", ".tsv", ".txt"]:
            sep = "," if ext == ".csv" else ("\t" if ext == ".tsv" else None)
            df = pd.read_csv(path, sep=sep)
            first_col = df.columns[0]
            if not np.issubdtype(df[first_col].dtype, np.number):
                id_series = df[first_col].astype(str)
                feat_df = df.drop(columns=[first_col])
                feat_mat = feat_df.to_numpy(dtype=np.float32)
                id_order = _load_node_id_list(NODE_ID_TSV)
                if id_order is None:
                    print("[info] 未提供 NODE_ID_TSV，按 CSV 顺序读取（不重排、无法填补）。")
                    assert feat_mat.shape[0] == n_expected
                    return torch.from_numpy(feat_mat).to(DEVICE)
                N = len(id_order)
                d = feat_mat.shape[1]
                full = np.zeros((N, d), dtype=np.float32)
                pos = {nid: i for i, nid in enumerate(id_series.tolist())}
                missing, extra = [], []
                for i, nid in enumerate(id_order):
                    j = pos.get(nid, None)
                    if j is not None:
                        full[i] = feat_mat[j]
                    else:
                        missing.append(nid)
                order_set = set(id_order)
                for nid in pos.keys():
                    if nid not in order_set:
                        extra.append(nid)
                if missing:
                    print(f"[warn] {os.path.basename(path)} 缺失 {len(missing)}/{N} 个节点特征，将按 '{MISSING_FILL}' 策略填充。")
                    if MISSING_FILL == "copy_main" and os.path.isfile(NODE_NPY):
                        main = np.load(NODE_NPY).astype(np.float32)
                        if main.shape == full.shape:
                            nid2idx = {nid: k for k, nid in enumerate(id_order)}
                            for nid in missing:
                                full[nid2idx[nid]] = main[nid2idx[nid]]
                        else:
                            print("[warn] copy_main 失败：主特征维度与该模态不一致，已退回 0 填充。")
                if extra:
                    print(f"[warn] {os.path.basename(path)} 发现 {len(extra)} 个额外ID（主节点集中不存在，已忽略）。")
                return torch.from_numpy(full).to(DEVICE)
            X = df.to_numpy(dtype=np.float32)
            assert X.shape[0] == n_expected
            return torch.from_numpy(X).to(DEVICE)
        raise ValueError(f"不支持的特征文件扩展名: {ext}")
    except ImportError:
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                try:
                    float(parts[0]); row = [float(x) for x in parts]
                except ValueError:
                    row = [float(x) for x in parts[1:]]
                data.append(row)
        X = np.asarray(data, dtype=np.float32)
        assert X.shape[0] == n_expected
        return torch.from_numpy(X).to(DEVICE)

# ---------- 仅有 TXT 时自动构建 ----------
def _maybe_build_from_txt():
    if not BUILD_FROM_TXT:
        return
    assert RAW_NODE_EMB_TXT and os.path.isfile(RAW_NODE_EMB_TXT), f"RAW_NODE_EMB_TXT 不存在: {RAW_NODE_EMB_TXT}"
    assert RAW_HYPERGRAPH_TXT and os.path.isfile(RAW_HYPERGRAPH_TXT), f"RAW_HYPERGRAPH_TXT 不存在: {RAW_HYPERGRAPH_TXT}"
    node_ids: List[str] = []
    feats: List[List[float]] = []
    with open(RAW_NODE_EMB_TXT, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line: continue
            parts = line.split()
            nid = parts[0]
            vec = list(map(float, parts[1:]))
            node_ids.append(nid)
            feats.append(vec)
    assert len(node_ids) > 0
    D = len(feats[0])
    for i, v in enumerate(feats):
        if len(v) != D:
            raise ValueError(f"[node_embeddings] 第{i+1}行维度不一致")
    Xnode_np = np.asarray(feats, dtype=np.float32)
    os.makedirs(os.path.dirname(NODE_NPY), exist_ok=True)
    np.save(NODE_NPY, Xnode_np)
    os.makedirs(os.path.dirname(NODE_ID_TSV), exist_ok=True)
    with open(NODE_ID_TSV, "w", encoding="utf-8") as f:
        f.write("id\n")
        for nid in node_ids:
            f.write(f"{nid}\n")
    node2idx = {nid: i for i, nid in enumerate(node_ids)}
    edges: List[List[int]] = []
    unknown_count = 0
    with open(RAW_HYPERGRAPH_TXT, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            start = 0
            if parts[0].lower() == "hyperedge":
                if len(parts) >= 2 and parts[1].isdigit():
                    start = 2
                else:
                    start = 1
            idxs = []
            for tok in parts[start:]:
                if tok in node2idx:
                    idxs.append(node2idx[tok])
                else:
                    unknown_count += 1
            if idxs:
                edges.append(sorted(set(idxs)))
    if unknown_count > 0:
        print(f"[warn] 超图中共有 {unknown_count} 个未知ID（不在节点列表中），已忽略。")
    assert len(edges) > 0, "RAW_HYPERGRAPH_TXT 没有有效超边，请检查格式。"
    os.makedirs(os.path.dirname(EDGE_LIST_TXT), exist_ok=True)
    with open(EDGE_LIST_TXT, "w", encoding="utf-8") as f:
        for j, idxs in enumerate(edges, 1):
            nid_line = " ".join(node_ids[i] for i in idxs)
            f.write(f"hyperedge {j} {nid_line}\n")
    N = len(node_ids); E = len(edges)
    rows, cols, data = [], [], []
    for j, idxs in enumerate(edges):
        rows.extend(idxs); cols.extend([j]*len(idxs)); data.extend([1]*len(idxs))
    H = sp.coo_matrix((data, (rows, cols)), shape=(N, E)).tocsr()
    os.makedirs(os.path.dirname(H_NPZ), exist_ok=True)
    sp.save_npz(H_NPZ, H)
    print(f"[build] 生成: H_NPZ={H_NPZ}, NODE_NPY={NODE_NPY}, NODE_ID_TSV={NODE_ID_TSV}, EDGE_LIST_TXT={EDGE_LIST_TXT}")

def _load_inputs() -> Tuple[sp.csr_matrix, np.ndarray, Optional[np.ndarray]]:
    if BUILD_FROM_TXT:
        _maybe_build_from_txt()
    assert os.path.isfile(H_NPZ), f"H_NPZ 不存在: {H_NPZ}"
    assert os.path.isfile(NODE_NPY), f"NODE_NPY 不存在: {NODE_NPY}"
    H = sp.load_npz(H_NPZ).tocsr()
    Xnode = np.load(NODE_NPY).astype(np.float32)
    Xedge = np.load(EDGE_NPY).astype(np.float32) if (EDGE_NPY and os.path.isfile(EDGE_NPY)) else None
    return H, Xnode, Xedge

# ---------- 稀疏与图算子 ----------
def _laplacian_from_H(H: sp.csr_matrix) -> sp.csr_matrix:
    n, E = H.shape
    De = np.asarray(H.sum(axis=0)).ravel(); De[De==0] = 1.0
    De_inv = sp.diags(1.0/De)
    T = H @ De_inv @ H.T
    Dv = np.asarray(T.sum(axis=1)).ravel(); Dv[Dv==0] = 1.0
    Dv_inv_sqrt = sp.diags(1.0/np.sqrt(Dv))
    L = sp.eye(n, format="csr") - Dv_inv_sqrt @ T @ Dv_inv_sqrt
    L = (L + L.T) * 0.5
    return L

def _torch_sparse_from_scipy(M: sp.csr_matrix, device=None) -> torch.Tensor:
    C = M.tocoo()
    idx = torch.from_numpy(np.vstack([C.row, C.col]).astype(np.int64, copy=False)).to(device)
    val = torch.from_numpy(C.data.astype(np.float32, copy=False)).to(device)
    return torch.sparse_coo_tensor(idx, val, size=C.shape, device=device).coalesce()

def _edge_readout_mean_fp32(z_v: torch.Tensor, H_sp: sp.csr_matrix | torch.Tensor) -> torch.Tensor:
    if isinstance(H_sp, torch.Tensor) and H_sp.is_sparse:
        H = H_sp.coalesce().float().to(z_v.device)
    else:
        H = _torch_sparse_from_scipy(H_sp, device=z_v.device).float()
    _, E = H.size()
    deg_e = torch.sparse.sum(H, dim=0).to_dense().clamp_min_(1.0).unsqueeze(1)
    z32 = z_v.to(torch.float32)
    with autocast(enabled=False, **AMP_DEVICE_KW):
        out32 = torch.sparse.mm(H.transpose(0,1), z32) / deg_e
    return out32.to(z_v.dtype)

class EdgeAggregator(nn.Module):
    def __init__(self, in_dim: int, mode: str = "mean"):
        super().__init__()
        self.mode = mode
        if mode == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, in_dim),
                nn.ReLU(),
                nn.Linear(in_dim, in_dim),
            )
        elif mode == "attn":
            self.query = nn.Linear(in_dim, 1, bias=False)

    @torch.no_grad()
    def init_from_nodes(self, Xnode: torch.Tensor, H_sp: sp.csr_matrix | torch.Tensor) -> torch.Tensor:
        device = Xnode.device
        out_dtype = Xnode.dtype
        if isinstance(H_sp, torch.Tensor) and H_sp.is_sparse:
            H = H_sp.coalesce().to(device)
        else:
            H = _torch_sparse_from_scipy(H_sp, device=device)
        H = H.float()
        Xt = Xnode.to(torch.float32)
        deg_e = torch.sparse.sum(H, dim=0).to_dense().clamp_min_(1.0).unsqueeze(1).float()
        with autocast(enabled=False, **AMP_DEVICE_KW):
            if self.mode == "mean":
                XE32 = torch.sparse.mm(H.transpose(0, 1), Xt) / deg_e
                return XE32.to(out_dtype)
            elif self.mode == "max":
                Hcoo = H.coalesce()
                rows, cols = Hcoo.indices()
                XE32 = torch.full((H.size(1), Xt.size(1)), -1e30, device=device, dtype=torch.float32)
                XE32.index_reduce_(0, cols, Xt.index_select(0, rows), reduce='amax', include_self=True)
                return XE32.to(out_dtype)
            elif self.mode == "attn":
                dev = H.device
                if hasattr(self, "query"):
                    Xnode = Xnode.to(self.query.weight.dtype)
                    q = self.query(Xnode).squeeze(-1).to(torch.float32)
                else:
                    q = torch.zeros(Xt.size(0), device=dev, dtype=torch.float32)
                Hcoo = H.coalesce()
                rows, cols = Hcoo.indices()
                scores = q[rows]
                exp_scores = scores.exp()
                denom = torch.zeros(H.size(1), device=dev, dtype=torch.float32)
                denom.index_add_(0, cols, exp_scores)
                weights = exp_scores / denom[cols].clamp_min_(1e-9)
                Xt32 = Xt.to(torch.float32)
                XE32 = torch.zeros(H.size(1), Xt.size(1), device=dev, dtype=torch.float32)
                XE32.index_add_(0, cols, Xt32[rows] * weights.unsqueeze(1))
                return XE32.to(out_dtype)
            elif self.mode == "mlp":
                XE32 = torch.sparse.mm(H.transpose(0, 1), Xt) / deg_e
                XE32 = self.mlp(XE32)
                return XE32.to(out_dtype)
            else:
                raise ValueError(f"Unknown EDGE_INIT_MODE={self.mode}")

# ---------- 双曲距离（标量/向量） ----------
def poincare_dist_c(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    c_val = float(c.item()) if torch.is_tensor(c) else float(c)
    x2 = (x * x).sum(dim=-1, keepdim=True)              # (...,1)
    y2 = (y * y).sum(dim=-1, keepdim=True)              # (...,1)
    one_cx = 1.0 - c_val * x2
    one_cy = 1.0 - c_val * y2
    diff2 = (x - y).pow(2).sum(dim=-1, keepdim=True)
    num = 2.0 * c_val * diff2
    den = (one_cx * one_cy).clamp_min_(eps)
    z = 1.0 + num / den
    d = torch.log(z + torch.sqrt((z - 1.0).clamp_min_(0.0) * (z + 1.0)))
    return d * (1.0 / math.sqrt(c_val))

# ---------- 双曲距离（矩阵版，内存友好） ----------
def poincare_pairwise_dist_c(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    x: (B, d), y: (C, d) -> (B, C) 的 Poincaré 距离矩阵
    内部统一用 fp32 计算，避免半精度数值问题；不产生 (B,C,d) 的中间张量
    """
    with autocast(enabled=False, **AMP_DEVICE_KW):
        x32 = x.to(torch.float32)
        y32 = y.to(torch.float32)
        c_val = float(c.item()) if torch.is_tensor(c) else float(c)

        x2 = (x32 * x32).sum(dim=-1, keepdim=True)          # (B,1)
        y2 = (y32 * y32).sum(dim=-1, keepdim=True).t()      # (1,C)
        one_cx = 1.0 - c_val * x2                           # (B,1)
        one_cy = 1.0 - c_val * y2                           # (1,C)

        xy = x32 @ y32.t()                                  # (B,C)
        diff2 = (x2 + y2 - 2.0 * xy).clamp_min(0.0)        # (B,C)
        num = 2.0 * c_val * diff2
        den = (one_cx @ one_cy).clamp_min_(eps)             # (B,C) 逐对外积

        z = 1.0 + num / den
        d = torch.log(z + torch.sqrt((z - 1.0).clamp_min_(0.0)) * torch.sqrt((z + 1.0)))
        d = d * (1.0 / math.sqrt(c_val))
        return d.to(x.dtype)

# ---------- Hutchinson 结构损失（补回缺失函数） ----------
def _struct_loss_hutch(h_rec: torch.Tensor, c: torch.Tensor, L_target_th: torch.Tensor, probes: int = 4) -> torch.Tensor:
    """
    用 Hutchinson trick 对齐重构表示的图 Laplacian（在切空间中近似）
    h_rec: (N,D_h) 双曲空间点；c: 曲率；L_target_th: 稀疏目标拉普拉斯 (N,N)；probes: 探针次数
    """
    with autocast(enabled=False, **AMP_DEVICE_KW):
        h_t = logmap0(h_rec, c)            # (N,D) 切空间
        N = h_t.size(0)
        h_t32 = h_t.to(torch.float32)
        s = h_t32.sum(dim=0)               # (D,)
        d = (h_t32 @ s).clamp_min(1e-9)    # (N,)
        dinvsqrt = 1.0 / torch.sqrt(d)     # (N,)
        loss = torch.zeros((), device=h_t32.device, dtype=h_t32.dtype)
        L32 = L_target_th.float().coalesce()

        for _ in range(probes):
            v = torch.empty(N, device=h_t32.device).bernoulli_(0.5).mul_(2).sub_(1).to(h_t32.dtype)  # Rademacher
            y  = dinvsqrt * v
            t1 = h_t32.t().mv(y)           # (D,)
            t2 = h_t32.mv(t1)              # (N,)
            Lhat_v = v - dinvsqrt * t2     # 近似 L_h(v)

            v32 = v.float()
            Ltar_v32 = torch.sparse.mm(L32, v32.unsqueeze(1)).squeeze(1)  # 稀疏乘
            Ltar_v = Ltar_v32.to(h_t32.dtype)
            Mv = Lhat_v - Ltar_v
            loss = loss + (Mv @ Mv) / (N * N)
        return loss / float(probes)

# ---------- 多正样本 InfoNCE（双曲，分块、流式 logsumexp） ----------
def mp_info_nce_hyperbolic(
    Z_anchor_h: torch.Tensor,
    Z_pos_list_h: List[torch.Tensor],
    c: torch.Tensor,
    tau: float = 0.3,
    pos_weights: Optional[List[float]] = None,
    row_chunk: int = 512,
    col_chunk: int = 2048,
    normalize_by_mean: bool = True
) -> torch.Tensor:
    device = Z_anchor_h.device
    N = Z_anchor_h.size(0)
    Z_all = torch.cat(Z_pos_list_h, dim=0)  # (M*N, d)

    if pos_weights is None:
        pos_weights = [1.0 / len(Z_pos_list_h)] * len(Z_pos_list_h)
    w = torch.tensor(pos_weights, device=device, dtype=torch.float32)
    w = (w.clamp_min(1e-8) / w.sum()).tolist()
    logw = torch.log(torch.tensor(w, device=device, dtype=torch.float32))

    # 估计距离尺度，避免温度敏感；降低样本数防止显存波动
    with torch.no_grad():
        if normalize_by_mean:
            s = min(N, 512)
            idx = torch.randperm(N, device=device)[:s]
            jdx = torch.randperm(Z_all.size(0), device=device)[:s]
            Xa = Z_anchor_h.index_select(0, idx)   # (s,d)
            Xb = Z_all.index_select(0, jdx)        # (s,d)
            d_mean = poincare_pairwise_dist_c(Xa, Xb, c).mean().clamp_min(1e-6)
        else:
            d_mean = torch.tensor(1.0, device=device)

    losses = []
    for i0 in range(0, N, row_chunk):
        i1 = min(N, i0 + row_chunk)
        a = Z_anchor_h[i0:i1]  # (B,d)

        # —— 流式分块计算分母的 logsumexp —— #
        denom_lse = None  # (B,)
        for j0 in range(0, Z_all.size(0), col_chunk):
            j1 = min(Z_all.size(0), j0 + col_chunk)
            b = Z_all[j0:j1]  # (C,d)
            d = poincare_pairwise_dist_c(a, b, c)           # (B,C)
            logits = (-(d / d_mean)) / tau                  # (B,C)
            cur_lse = torch.logsumexp(logits, dim=1)        # (B,)
            denom_lse = cur_lse if (denom_lse is None) else torch.logaddexp(denom_lse, cur_lse)

        # —— 多正样本（BP/MF/CC）的加权 logsumexp —— #
        pos_logits_each = []
        for k, Zm in enumerate(Z_pos_list_h):
            b_pos = Zm[i0:i1]                               # (B,d) 与 a 对齐
            d_pos = poincare_dist_c(a, b_pos, c)            # (B,1)
            pos_logits_each.append((-(d_pos / d_mean)) / tau + logw[k])
        pos_logits = torch.logsumexp(torch.cat(pos_logits_each, dim=1), dim=1)  # (B,)

        loss_i = -(pos_logits - denom_lse).mean()
        losses.append(loss_i)

    return torch.stack(losses).mean()

@torch.no_grad()
def _nce_top1_acc_hyperbolic(Z_anchor_h: torch.Tensor, Z_pos_list_h: List[torch.Tensor], c: torch.Tensor,
                             row_chunk: int = 512, col_chunk: int = 2048) -> float:
    device = Z_anchor_h.device
    N = Z_anchor_h.size(0)
    Z_all = torch.cat(Z_pos_list_h, dim=0)  # (M*N,d)
    hits = 0
    for i0 in range(0, N, row_chunk):
        i1 = min(N, i0 + row_chunk)
        a = Z_anchor_h[i0:i1]
        best_d = torch.full((i1 - i0,), float("inf"), device=device)
        argmin = torch.full((i1 - i0,), -1, device=device, dtype=torch.long)
        for j0 in range(0, Z_all.size(0), col_chunk):
            j1 = min(Z_all.size(0), j0 + col_chunk)
            b = Z_all[j0:j1]
            d = poincare_pairwise_dist_c(a, b, c)  # (B,Cchunk)
            vals, idxs = d.min(dim=1)
            better = vals < best_d
            argmin[better] = idxs[better] + j0
            best_d[better] = vals[better]
        idx0 = torch.arange(i0, i1, device=device)
        # 三段拼接：命中任一模态的自身位置视为 Top-1 正确
        ok = (argmin == idx0) | (argmin == (idx0 + N)) | (argmin == (idx0 + 2*N))
        hits += ok.sum().item()
    return hits / float(N)

def _save_hyperedges_nodes_txt(path_txt: str, H_sp: sp.csr_matrix, node_ids: List[str]) -> None:
    E = H_sp.shape[1]
    assert len(node_ids) == H_sp.shape[0], "节点ID数与H行数不一致"
    with open(path_txt, "w", encoding="utf-8") as f:
        for e in range(E):
            col = H_sp.getcol(e)
            rows = col.nonzero()[0].tolist()
            names = [node_ids[i] for i in rows]
            # [Fix] 保持与读取逻辑一致，补上 'hyperedge' 前缀
            line = " ".join(["hyperedge", str(e+1)] + names)
            f.write(line + "\n")

@torch.no_grad()
def _ema_update(student: nn.Module, teacher: nn.Module, m: float = 0.999):
    for (n_s, p_s), (n_t, p_t) in zip(student.named_parameters(), teacher.named_parameters()):
        p_t.data.mul_(m).add_(p_s.data, alpha=(1.0 - m))
    for (n_s, b_s), (n_t, b_t) in zip(student.named_buffers(), teacher.named_buffers()):
        if torch.is_floating_point(b_t):
            b_t.copy_(b_s)

# ---------- 优化器分组 ----------
def _build_param_groups(modules: List[nn.Module], base_lr: float, weight_decay: float):
    seen = set()
    named = []
    for m in modules:
        for n, p in m.named_parameters(recurse=True):
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            named.append((n, p))
    decay, no_decay = [], []
    for n, p in named:
        name_low = n.lower()
        is_bias = n.endswith("bias")
        is_norm = ("norm" in name_low) or ("bn" in name_low) or ("layernorm" in name_low)
        is_scalar = (p.ndim == 1 and p.numel() == p.shape[0])
        is_curv = ("curv" in name_low) or ("curvature" in name_low)
        if is_bias or is_norm or is_scalar or is_curv:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "lr": base_lr,       "weight_decay": weight_decay},
        {"params": no_decay, "lr": base_lr*0.5, "weight_decay": 0.0},
    ]
    return groups

def _all_params(*mods):
    for m in mods:
        for p in m.parameters():
            yield p

# ---------- 从超图构造节点-节点邻接 ----------
def _adjacency_from_H(H: sp.csr_matrix, row_norm: bool = True) -> sp.csr_matrix:
    n, E = H.shape
    De = np.asarray(H.sum(axis=0)).ravel()
    De[De == 0] = 1.0
    De_inv = sp.diags(1.0 / De)
    A = H @ De_inv @ H.T
    A.setdiag(0.0); A.eliminate_zeros()
    if row_norm:
        Dv = np.asarray(A.sum(axis=1)).ravel()
        Dv[Dv == 0] = 1.0
        A = sp.diags(1.0 / Dv) @ A
    return A.tocsr()

# ---------- 自适应权重：邻接余弦相似度 ----------
def _adj_cosine_similarity(A1: sp.csr_matrix, A2: sp.csr_matrix) -> float:
    M = A1.multiply(A2)
    num = M.sum()
    den = np.sqrt((A1.multiply(A1)).sum() * (A2.multiply(A2)).sum()) + 1e-12
    val = float(num / den) if den > 0 else 0.0
    return max(0.0, min(1.0, val))

def _compute_modal_weights(A_main_sp: sp.csr_matrix, H_mm: Dict[str, sp.csr_matrix]) -> Dict[str, float]:
    sims = {}
    for m, Hm in H_mm.items():
        Am = _adjacency_from_H(Hm, row_norm=True)
        sims[m] = _adj_cosine_similarity(A_main_sp, Am)
    vals = np.array([max(MIN_WEIGHT_EPS, sims[m]) for m in MODALITIES], dtype=np.float64)
    vals = vals / vals.sum()
    return {m: float(vals[i]) for i, m in enumerate(MODALITIES)}

# ---------- 行重排/扩展：把模态 H 的行对齐到主节点顺序 ----------
def _guess_modal_id_tsv(m: str, h_path: str) -> Optional[str]:
    base, _ = os.path.splitext(h_path)
    cand = base + "_node_index.tsv"
    return cand if os.path.isfile(cand) else None

def _reindex_rows_to_master(Hm: sp.csr_matrix, modal_ids: List[str], master_ids: List[str], name: str) -> sp.csr_matrix:
    Nm = Hm.shape[0]
    assert Nm == len(modal_ids), f"[{name}] H 行数 {Nm} 与提供的 ID 数 {len(modal_ids)} 不符"
    N = len(master_ids)
    pos_master = {nid: i for i, nid in enumerate(master_ids)}
    row_map = -np.ones(Nm, dtype=np.int64)
    hit = 0
    for i, nid in enumerate(modal_ids):
        j = pos_master.get(nid, -1)
        row_map[i] = j
        if j >= 0: hit += 1
    cover = hit / float(N)
    print(f"[align:{name}] 覆盖到主节点的比例={cover:.4f} (命中 {hit}/{N}); 其余将补零行。")
    Hm = Hm.tocoo()
    keep = row_map[Hm.row] >= 0
    rows_new = row_map[Hm.row[keep]]
    cols_new = Hm.col[keep]
    data_new = Hm.data[keep]
    H_new = sp.coo_matrix((data_new, (rows_new, cols_new)), shape=(N, Hm.shape[1]), dtype=Hm.dtype).tocsr()
    return H_new

# ---------- 多模态加载（带自动对齐） ----------
def _load_mm(modalities: List[str], n_expected: int, D_ref: int):
    master_ids = _load_master_ids()
    assert len(master_ids) == n_expected, f"主节点 ID 数 {len(master_ids)} != N {n_expected}"
    H_mm, Ht_cache, X_mm, adapters, L_mm = {}, {}, {}, nn.ModuleDict(), {}
    for m in modalities:
        path = H_MM_PATH.get(m, "")
        assert path and os.path.isfile(path), f"[{m}] 专属超图不存在: {path}"
        Hm_raw = sp.load_npz(path).tocsr()
        modal_id_tsv = MODAL_NODE_ID_TSV.get(m, "") or _guess_modal_id_tsv(m, path)
        modal_ids = _load_node_id_list(modal_id_tsv) if modal_id_tsv else None
        if modal_ids is None:
            if Hm_raw.shape[0] != n_expected:
                raise AssertionError(
                    f"[{m}] H 行数 {Hm_raw.shape[0]} != N {n_expected}，且找不到对应的节点ID TSV。\n"
                    f"请创建 TSV（第一列名 id），路径可填入 MODAL_NODE_ID_TSV['{m}']，或在 {path} 同目录放置 {os.path.splitext(path)[0]}_node_index.tsv。"
                )
            else:
                Hm = Hm_raw
        else:
            Hm = _reindex_rows_to_master(Hm_raw, modal_ids, master_ids, name=m)
        assert Hm.shape[0] == n_expected, f"[{m}] 对齐后 H 行数仍不等于 N ({Hm.shape[0]} != {n_expected})"
        H_mm[m] = Hm
        Ht_cache[m] = scipy_csr_to_torch_coo(Hm, device=DEVICE)

        xpath = X_MM_PATH.get(m, "")
        if xpath and os.path.isfile(xpath):
            X_mm[m] = _load_matrix_any(xpath, n_expected=n_expected)
        else:
            X_mm[m] = None
        if X_mm[m] is not None and X_mm[m].size(1) != D_ref:
            adapters[m] = nn.Linear(X_mm[m].size(1), D_ref, bias=False).to(DEVICE)
        else:
            adapters[m] = nn.Identity()

        Lm = _laplacian_from_H(Hm)
        L_mm[m] = _torch_sparse_from_scipy(Lm, device=DEVICE).float()
    return H_mm, Ht_cache, X_mm, adapters, L_mm

def _get_modal_tensor(X_mm_m: Optional[torch.Tensor], Xnode_main: torch.Tensor, adapters_m: nn.Module):
    X_in = X_mm_m if X_mm_m is not None else Xnode_main
    return adapters_m(X_in)

# ---------- 最小 manifold 适配器 ----------
class _ManifoldAdapter:
    def logmap0(self, x, c): return logmap0(x, c)
    def expmap0(self, u, c): return expmap0(u, c)
    def proj(self, x, c): return x
    def proj_tan0(self, u, c): return u
    def mobius_matvec(self, W, x, c):
        u = logmap0(x, c)
        v = F.linear(u, W)
        return expmap0(v, c)
    def mobius_add(self, x, y, c):
        u = logmap0(x, c) + logmap0(y, c)
        return expmap0(u, c)

# ---------- 反塌缩正则（新增） ----------
def _vicreg_var_cov_loss(z_tan: torch.Tensor, var_target: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    z_tan: (N, D) 切空间表示
    返回: (L_var, L_cov)
    L_var: ReLU(var_target - std)^2 的均值，鼓励每维 std >= var_target
    L_cov: 去相关项，惩罚协方差矩阵的非对角元素
    """
    N, D = z_tan.size()
    z = z_tan - z_tan.mean(dim=0, keepdim=True)
    # 方差项
    std = z.std(dim=0, unbiased=False) + 1e-12
    l_var = torch.relu(var_target - std).pow(2).mean()
    # 协方差项
    cov = (z.t() @ z) / max(1, N - 1)  # (D, D)
    cov_off = cov - torch.diag(torch.diag(cov))
    l_cov = (cov_off.pow(2).sum()) / (D * D)
    return l_var, l_cov

# ===== 覆盖入口：CLI 与环境变量（放在 def run() 之前） =====
import argparse as _argp

# 新增一个开关变量，用于总控是否启用动态重构（默认 True 与原逻辑一致）
DO_REBUILD = True

def _to_bool_flag(x) -> bool:
    if x is None:
        return False
    s = str(x).strip().lower()
    return s in ("1", "true", "yes", "y", "on")

def _apply_overrides_from_cli_and_env():
    """
    允许用命令行覆盖：tau/lr/hidden/layers_vae/lambda_con/lambda_struct/struct_probes/
                   rebuild_on/auto_modal_weights/out_dir/seed
    允许用环境变量覆盖：REBUILD_START/REBUILD_EVERY/REBUILD_K
    """
    global TAU, LR, HIDDEN_DIM, NUM_LAYERS_VAE
    global LAMBDA_CON_NODE, LAMBDA_STRUCT, STRUCT_PROBES
    global AUTO_MODAL_WEIGHTS, OUT_DIR, DO_REBUILD
    global REBUILD_START, REBUILD_EVERY, REBUILD_K

    # 1) 解析最少量 CLI 参数（与超参搜索脚本一致的名字）
    ap = _argp.ArgumentParser(add_help=False)
    ap.add_argument("--tau", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--layers_vae", type=int)
    ap.add_argument("--lambda_con", type=float)
    ap.add_argument("--lambda_struct", type=float)
    ap.add_argument("--struct_probes", type=int)
    ap.add_argument("--rebuild_on", type=str)          # "0"/"1" 或 "true"/"false"
    ap.add_argument("--auto_modal_weights", type=str)  # "0"/"1"
    ap.add_argument("--out_dir", type=str)
    ap.add_argument("--seed", type=int)                # 如不传，则仍用下方 _set_seed(42)
    args, _unknown = ap.parse_known_args()

    if args.tau is not None:            TAU = float(args.tau)
    if args.lr is not None:             LR = float(args.lr)
    if args.hidden is not None:         HIDDEN_DIM = int(args.hidden)
    if args.layers_vae is not None:     NUM_LAYERS_VAE = int(args.layers_vae)
    if args.lambda_con is not None:     LAMBDA_CON_NODE = float(args.lambda_con)
    if args.lambda_struct is not None:  LAMBDA_STRUCT = float(args.lambda_struct)
    if args.struct_probes is not None:  STRUCT_PROBES = int(args.struct_probes)

    if args.rebuild_on is not None:
        DO_REBUILD = _to_bool_flag(args.rebuild_on)
    # AUTO_MODAL_WEIGHTS 也是 bool 型开关
    if args.auto_modal_weights is not None:
        AUTO_MODAL_WEIGHTS = _to_bool_flag(args.auto_modal_weights)

    if args.out_dir:
        OUT_DIR = args.out_dir

    # 2) 环境变量覆写动态重构三参数（配合阶段二脚本）
    _env = os.environ
    if "REBUILD_START_OVERRIDE" in _env:
        try: REBUILD_START = int(_env["REBUILD_START_OVERRIDE"])
        except: pass
    if "REBUILD_EVERY_OVERRIDE" in _env:
        try: REBUILD_EVERY = int(_env["REBUILD_EVERY_OVERRIDE"])
        except: pass
    if "REBUILD_K_OVERRIDE" in _env:
        try: REBUILD_K = int(_env["REBUILD_K_OVERRIDE"])
        except: pass

    # 3) 种子可选覆写（如你想从外部控制）
    if getattr(args, "seed", None) is not None:
        # 将 _set_seed(42) 里的 42 改成传入值的方式：保存到一个全局变量供 run() 使用
        globals()["_EXTERN_SEED"] = int(args.seed)
    else:
        globals()["_EXTERN_SEED"] = None

# 调用一次，应用覆写
_apply_overrides_from_cli_and_env()



# ================= 训练主流程 =================
def run():
    _set_seed(globals().get("_EXTERN_SEED") or 42)
    os.makedirs(OUT_DIR, exist_ok=True)
    logger = SimpleLogger()

    H_sp, Xnode_np, Xedge_np = _load_inputs()
    N, D = Xnode_np.shape
    H_t = scipy_csr_to_torch_coo(H_sp, device=DEVICE)
    Xnode = torch.from_numpy(Xnode_np).to(DEVICE)

    # 主图邻接（供 HypGNN 使用）
    A_main_sp = _adjacency_from_H(H_sp, row_norm=True)
    A_main_t  = _torch_sparse_from_scipy(A_main_sp, device=DEVICE).float()

    # --- 统一的边初始化器 ---
    edge_init = EdgeAggregator(in_dim=D, mode=EDGE_INIT_MODE).to(DEVICE)

    # 若外部 EDGE_NPY 不存在或行数与 H 不一致，重建
    E0 = H_sp.shape[1]
    if (Xedge_np is None) or (Xedge_np.shape[0] != E0):
        if Xedge_np is not None:
            print(f"[warn] EDGE_NPY 行数({Xedge_np.shape[0]})与 H 列数({E0})不一致，将按 {EDGE_INIT_MODE} 重建边特征并覆盖保存。")
        with torch.no_grad():
            Xedge_t = edge_init.init_from_nodes(Xnode, H_sp)
        Xedge_np = Xedge_t.detach().cpu().numpy().astype(np.float32)
    Xedge = torch.from_numpy(Xedge_np).to(DEVICE)

    enable_mm = USE_MULTI_MODAL and (len(MODALITIES) > 0)
    if enable_mm:
        H_mm, Ht_cache, X_mm, adapters, L_mm = _load_mm(MODALITIES, n_expected=N, D_ref=D)
    else:
        H_mm, Ht_cache, X_mm, adapters, L_mm = {}, {}, {}, nn.ModuleDict(), {}

    # 各模态邻接（供 HypGNN 使用）
    A_mm_t = {}
    if enable_mm:
        for m in MODALITIES:
            A_mm_sp = _adjacency_from_H(H_mm[m], row_norm=True)
            A_mm_t[m] = _torch_sparse_from_scipy(A_mm_sp, device=DEVICE).float()

    # ---- 自适应权重（初始化） ----
    if AUTO_MODAL_WEIGHTS and enable_mm:
        modal_weights = _compute_modal_weights(A_main_sp, H_mm)
        struct_weights = dict(modal_weights)
    else:
        modal_weights = {m: 1.0/len(MODALITIES) for m in MODALITIES}
        struct_weights = dict(modal_weights)

    print("[init] modal_weights (InfoNCE):", {k: round(v, 4) for k, v in modal_weights.items()})
    print("[init] struct_weights (Hutch): ", {k: round(v, 4) for k, v in struct_weights.items()})

    attn = StackedNodeEdgeAttention(dim=D, num_layers=NUM_LAYERS_ATTN, num_heads=4, dropout=0.1).to(DEVICE)
    curv = Curvature(1.0, learnable=True).to(DEVICE)
    encoder = HyperbolicEncoder(in_dim=D, hidden_dim=HIDDEN_DIM, n_layers=NUM_LAYERS_VAE, curvature=curv).to(DEVICE)
    decoder = HyperbolicDecoder(hidden_dim=HIDDEN_DIM, out_dim=D, n_layers=1, curvature=curv).to(DEVICE)

    if EDGE_ENCODER_SEPARATE:
        edge_encoder = HyperbolicEncoder(in_dim=D, hidden_dim=HIDDEN_DIM, n_layers=NUM_LAYERS_VAE, curvature=curv).to(DEVICE)
    else:
        edge_encoder = encoder

    teacher_encoder = copy.deepcopy(encoder).to(DEVICE)
    for p in teacher_encoder.parameters():
        p.requires_grad_(False)
    teacher_encoder.eval()

    # HypGNN 模块
    if USE_HYP_GNN:
        manifold = _ManifoldAdapter()
        hyp_gnn = HyperbolicGraphConvolution(
            manifold=manifold,
            in_features=HIDDEN_DIM,
            out_features=HIDDEN_DIM,
            c_in=curv(), c_out=curv(),
            dropout=HYP_GNN_DROPOUT,
            act=nn.ReLU(),
            use_bias=True,
            use_att=HYP_GNN_USE_ATT,
            local_agg=HYP_GNN_LOCAL_AGG
        ).to(DEVICE)
    else:
        hyp_gnn = nn.Identity().to(DEVICE)

    # 构建优化器
    modules_for_opt = [attn, encoder, decoder, edge_encoder, adapters if enable_mm else nn.ModuleList(), curv]
    if USE_HYP_GNN:
        modules_for_opt.append(hyp_gnn)
    param_groups = _build_param_groups(modules=modules_for_opt, base_lr=LR, weight_decay=WEIGHT_DECAY)
    opt = torch.optim.AdamW(param_groups)
    c_ema = CurvatureEMA(0.99)

    L_target = _laplacian_from_H(H_sp)
    L_target_th = _torch_sparse_from_scipy(L_target, device=DEVICE).float()
    key_edge_idx = select_key_edge_indices(H_sp, KEY_EDGES_TOPK)

    try:
        from torch.amp import GradScaler as _GradScaler
        scaler = _GradScaler(enabled=(AMP_DEVICE == "cuda"))
    except Exception:
        class _DummyScaler:
            def scale(self, x): return x
            def unscale_(self, *args, **kwargs): pass
            def step(self, opt): opt.step()
            def update(self): pass
        scaler = _DummyScaler()

    def _apply_hypgnn(z_h: torch.Tensor, A_t: torch.Tensor) -> torch.Tensor:
        if not USE_HYP_GNN:
            return z_h
        c_now = curv()
        hyp_gnn.linear.c = c_now
        hyp_gnn.agg.c = c_now
        hyp_gnn.hyp_act.c_in = c_now
        hyp_gnn.hyp_act.c_out = c_now
        out, _ = hyp_gnn((z_h, A_t))
        return out

    for epoch in range(1, EPOCHS+1):
        opt.zero_grad()
        with autocast(**AMP_DEVICE_KW):
            # 主支路：在 PPI 上的注意力前处理
            node_x, edge_x = attn(Xnode, Xedge, H_t)

            # ---------------- 多正样本双曲对比（主力项） ----------------
            L_con_node = torch.tensor(0.0, device=DEVICE); acc_node = 0.0
            if USE_CONTRAST and (LAMBDA_CON_NODE > 0):
                assert DUAL_VIEW_MODE == "ppi_vs_modal_multi"
                # 视图A：PPI 原始视图
                Xedge_ppi_init = edge_init.init_from_nodes(Xnode, H_sp)
                node_x_ppi, _ = attn(Xnode, Xedge_ppi_init, H_t)
                z_ppi, _, _ = encoder(node_x_ppi)
                z_ppi = _apply_hypgnn(z_ppi, A_main_t)

                N_total = z_ppi.size(0)
                if N_total > CONTRAST_NODE_BATCH:
                    idx = torch.randperm(N_total, device=z_ppi.device)[:CONTRAST_NODE_BATCH]
                    Zppi = z_ppi.index_select(0, idx)
                else:
                    idx = None
                    Zppi = z_ppi

                Z_pos_list, pos_w = [], []
                for m in DUAL_VIEW_MODALITIES:
                    Xm_in = _get_modal_tensor(X_mm.get(m, None), Xnode, adapters[m])
                    Xedge_m_init = edge_init.init_from_nodes(Xm_in, H_mm[m])
                    node_x_m, _ = attn(Xm_in, Xedge_m_init, Ht_cache[m])
                    z_m, _, _ = encoder(node_x_m)
                    z_m = _apply_hypgnn(z_m, A_mm_t[m])
                    Zm = z_m.index_select(0, idx) if idx is not None else z_m
                    Z_pos_list.append(Zm)
                    pos_w.append(float(modal_weights.get(m, 1.0/len(DUAL_VIEW_MODALITIES))))
                L_con_node = mp_info_nce_hyperbolic(
                    Z_anchor_h=Zppi, Z_pos_list_h=Z_pos_list, c=curv(), tau=TAU,
                    pos_weights=pos_w, row_chunk=512, col_chunk=2048
                )
                acc_node = _nce_top1_acc_hyperbolic(Zppi, Z_pos_list, curv(), row_chunk=512, col_chunk=2048)

            # ---------------- 主干VAE ----------------
            node_x_shared = node_x
            z_shared_student, mu, logvar = encoder(node_x_shared)
            z_shared_for_tasks = _apply_hypgnn(z_shared_student, A_main_t)

            # 重构与KL
            z_v = z_shared_student
            h_rec = decoder(z_v)
            L_rec_feat = features_recon_loss(h_rec, node_x_shared, curv())
            L_kl = vae_kld(mu, logvar)

            # 结构损失（按三类 GO 的拉普拉斯**自适应加权**）
            if LAMBDA_STRUCT > 0 and STRUCT_MODE == "hutch":
                if enable_mm and len(MODALITIES) > 0:
                    L_struct = torch.tensor(0.0, device=DEVICE)
                    for m in MODALITIES:
                        Lm = L_mm.get(m, None)
                        if Lm is not None:
                            L_struct = L_struct + struct_weights.get(m, 1.0/len(MODALITIES)) * _struct_loss_hutch(
                                h_rec, curv(), Lm, probes=STRUCT_PROBES
                            )
                else:
                    L_target_th_local = _torch_sparse_from_scipy(_laplacian_from_H(H_sp), device=DEVICE).float()
                    L_struct = _struct_loss_hutch(h_rec, curv(), L_target_th_local, probes=STRUCT_PROBES)
            else:
                L_struct = torch.tensor(0.0, device=DEVICE)

            # ---------- 反塌缩正则（切空间） ----------
            L_var = torch.tensor(0.0, device=DEVICE)
            L_cov = torch.tensor(0.0, device=DEVICE)
            if ANTI_COLLAPSE:
                z_tan_shared = logmap0(z_shared_for_tasks, curv())  # 切空间
                l_var, l_cov = _vicreg_var_cov_loss(z_tan_shared, var_target=VAR_TARGET)
                L_var = l_var
                L_cov = l_cov

            beta_kl_now = _beta_kl(epoch)
            lambda_con_node_now = (LAMBDA_CON_NODE * _linear_ramp(epoch, WARMUP_CONTRAST_EPOCHS)) if USE_CONTRAST else 0.0
            lambda_struct_now   = LAMBDA_STRUCT * _linear_ramp(epoch, WARMUP_STRUCT_EPOCHS)

            loss = (
                LAMBDA_VAE * (L_rec_feat + beta_kl_now * L_kl)
                + lambda_struct_now * L_struct
                + lambda_con_node_now * L_con_node
                + (VAR_LOSS_WEIGHT * L_var if ANTI_COLLAPSE else 0.0)       # [Anti-collapse]
                + (COV_LOSS_WEIGHT * L_cov if ANTI_COLLAPSE else 0.0)       # [Anti-collapse]
            )

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_clip(list(_all_params(
            attn, encoder, decoder, edge_encoder,
            adapters if enable_mm else nn.ModuleList(),
            curv, hyp_gnn if USE_HYP_GNN else nn.Identity()
        )), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()

        _ema_update(encoder, teacher_encoder, m=EMA_MOMENTUM)

        with torch.no_grad():
            l2_normalize_(node_x)
        _ = c_ema.step(curv())

        if (epoch % PRINT_WEIGHTS_EVERY) == 0:
            print(f"[weights@{epoch:03d}] MP-InfoNCE pos_w:", {k: round(v,4) for k,v in modal_weights.items()},
                  "| struct_w:", {k: round(v,4) for k,v in struct_weights.items()})

        # 打印切空间统计，观察是否有塌缩倾向
        with torch.no_grad():
            z_tan_dbg = logmap0(z_shared_for_tasks, curv())
            dbg_std = float(z_tan_dbg.std().item())
            dbg_mean = float(z_tan_dbg.mean().item())
        print(f"[Epoch {epoch:03d}] "
              f"loss={loss.item():.4f} | rec={L_rec_feat.item():.4f} "
              f"| kl={L_kl.item():.4f} (β={beta_kl_now:.2f}) "
              f"| struct={L_struct.item():.4f} (λ={lambda_struct_now:.2f}) "
              f"| conN={L_con_node.item():.4f} (λ={lambda_con_node_now:.2f}, acc={acc_node:.3f}) "
              f"| var={L_var.item():.4f} cov={L_cov.item():.4f} "
              f"| std(tan)={dbg_std:.4e} mean(tan)={dbg_mean:.4e} "
              f"| c={curv().item():.4f} | hypgnn={'ON' if USE_HYP_GNN else 'OFF'} | contrast={'ON' if USE_CONTRAST else 'OFF'} "
              f"| dual={DUAL_VIEW_MODE}")

        # 动态重建超图 + 自适应权重刷新
        if DO_REBUILD and (epoch >= REBUILD_START) and ((epoch % REBUILD_EVERY) == 0):
            with torch.no_grad():
                z_for_rebuild = z_shared_for_tasks
                z_tan = logmap0(z_for_rebuild, curv()).detach().cpu().numpy()
                H_sp = rebuild_hypergraph(z_tan, k=REBUILD_K, H_prev=H_sp, keep_topk_prev=KEEP_TOPK_PREV)
                H_t = scipy_csr_to_torch_coo(H_sp, device=DEVICE)
                # 更新主图邻接
                A_main_sp = _adjacency_from_H(H_sp, row_norm=True)
                A_main_t  = _torch_sparse_from_scipy(A_main_sp, device=DEVICE).float()
                # 刷新结构目标
                L_target = _laplacian_from_H(H_sp)
                L_target_th = _torch_sparse_from_scipy(L_target, device=DEVICE).float()
                key_edge_idx = select_key_edge_indices(H_sp, KEY_EDGES_TOPK)
                # 重建边特征（不落盘）
                _ = edge_init.init_from_nodes(Xnode, H_sp)
                # **权重重算**
                if AUTO_MODAL_WEIGHTS and enable_mm:
                    modal_weights = _compute_modal_weights(A_main_sp, H_mm)
                    struct_weights = dict(modal_weights)
                    print(f"[reweight@{epoch:03d}] MP-InfoNCE pos_w:", {k: round(v,4) for k,v in modal_weights.items()},
                          "| struct_w:", {k: round(v,4) for k,v in struct_weights.items()})

    os.makedirs(OUT_DIR, exist_ok=True)
    with torch.no_grad():
        # 最终导出：仍以主支路（PPI）作为任务表示导出
        Xedge_final = edge_init.init_from_nodes(Xnode, H_sp)
        node_x, edge_x = attn(Xnode, Xedge_final, H_t)
        z_v, _, _ = encoder(node_x)
        z_v = _apply_hypgnn(z_v, A_main_t)

        # [Anti-collapse] 导出前进行稳定化处理（切空间）
        z_v_tan = logmap0(z_v, curv())
        # 注入极小抖动，避免精确 0
        z_v_tan = z_v_tan + EXPORT_JITTER * torch.randn_like(z_v_tan)
        # 如果整体标准差过低或出现 NaN/Inf，则与输入特征(标准化后)小比例混合
        need_mix = False
        std_mean = float(z_v_tan.std().item())
        if not torch.isfinite(z_v_tan).all() or std_mean < MIN_EXPORT_STD:
            need_mix = True
        if need_mix:
            x_fallback = node_x.to(z_v_tan.dtype)
            x_fallback = x_fallback - x_fallback.mean(dim=0, keepdim=True)
            x_fallback = x_fallback / x_fallback.std(dim=0, keepdim=True).clamp_min(1e-6)
            z_v_tan = (1.0 - EXPORT_MIX_RATIO) * z_v_tan + EXPORT_MIX_RATIO * x_fallback

        z_v_euclid = z_v_tan.cpu().numpy()
        np.save(os.path.join(OUT_DIR, "z_v_euclid.npy"), z_v_euclid)

        z_e_euclid = _edge_readout_mean_fp32(z_v_tan, H_sp).cpu().numpy()
        np.save(os.path.join(OUT_DIR, "z_e_euclid.npy"), z_e_euclid)

        node_ids = _load_node_ids(n_nodes=z_v_euclid.shape[0])
        edge_ids = _load_edge_ids(n_edges=z_e_euclid.shape[0])

        _save_embeddings_txt(os.path.join(OUT_DIR, "z_v_euclid.txt"), node_ids, z_v_euclid, fmt="%.16f")
        _save_embeddings_txt(os.path.join(OUT_DIR, "z_e_euclid.txt"), edge_ids, z_e_euclid, fmt="%.16f")
        _save_hyperedges_nodes_txt(os.path.join(OUT_DIR, "hyperedges_final.txt"), H_sp, node_ids)

        with open(os.path.join(OUT_DIR, "curvature_final.txt"), "w", encoding="utf-8") as f:
            f.write(f"{curv().item():.8f}\n")
        with open(os.path.join(OUT_DIR, "run_summary.yaml"), "w", encoding="utf-8") as f:
            f.write(f"curvature: {curv().item():.8f}\n")
            f.write(f"use_hyp_gnn: {USE_HYP_GNN}\nuse_contrast: {USE_CONTRAST}\n")
            f.write(f"epochs: {EPOCHS}\nhidden_dim: {HIDDEN_DIM}\n")
            f.write(f"dual_view_mode: {DUAL_VIEW_MODE}\n")
            f.write(f"dual_view_modalities: {','.join(DUAL_VIEW_MODALITIES)}\n")
            f.write(f"anti_collapse: {ANTI_COLLAPSE}\n")
            f.write(f"auto_modal_weights: {AUTO_MODAL_WEIGHTS}\n")

    print("Done. Embeddings saved to:", OUT_DIR)
    print("  - z_v_euclid.npy / z_v_euclid.txt (节点)")
    print("  - z_e_euclid.npy / z_e_euclid.txt (超边)")
    print("  - hyperedges_final.txt (超边清单：编号 节点名1 节点名2 ...)")

# ====== 辅助：ID 与 TXT ======
def _load_node_ids(n_nodes: int) -> List[str]:
    ids = [f"node_{i}" for i in range(n_nodes)]
    try:
        import pandas as pd
        if NODE_ID_TSV and os.path.isfile(NODE_ID_TSV):
            df = pd.read_csv(NODE_ID_TSV, sep="\t")
            for cand in ["protein_id", "id", "ID", "name", "protein", "gene", "uniprot"]:
                if cand in df.columns:
                    vals = df[cand].astype(str).tolist()
                    if len(vals) == n_nodes: return vals
                    break
            vals = df[df.columns[0]].astype(str).tolist()
            if len(vals) == n_nodes: return vals
    except Exception as e:
        print(f"[warn] 读取 NODE_ID_TSV 失败，改用占位名: {e}")
    return ids

def _load_edge_ids(n_edges: int) -> List[str]:
    ids = [f"hyperedge_{i+1}" for i in range(n_edges)]
    try:
        if EDGE_LIST_TXT and os.path.isfile(EDGE_LIST_TXT):
            names = []
            with open(EDGE_LIST_TXT, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and parts[0].lower() == "hyperedge" and len(parts) >= 2:
                        names.append(f"hyperedge_{parts[1]}")
            if len(names) == n_edges: return names
    except Exception as e:
        print(f"[warn] 读取 EDGE_LIST_TXT 失败，改用占位名: {e}")
    return ids

def _save_embeddings_txt(path_txt: str, ids: List[str], Z: np.ndarray, fmt: str = "%.10f") -> None:
    assert len(ids) == Z.shape[0], f"ID 数量 {len(ids)} 与嵌入行数 {Z.shape[0]} 不一致"
    with open(path_txt, "w", encoding="utf-8") as f:
        for name, vec in zip(ids, Z):
            f.write(name)
            for x in vec.tolist():
                f.write(" " + (fmt % float(x)))
            f.write("\n")

if __name__ == "__main__":
    run()


