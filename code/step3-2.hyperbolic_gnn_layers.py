# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

# ========= 新增：Poincaré 球距离（数值稳定） =========
def poincare_dist(
    x: torch.Tensor,
    y: torch.Tensor,
    c,
    eps: float = 1e-5
) -> torch.Tensor:
    """
    Poincaré-ball 距离，曲率 c>0。
    公式：
      d_c(x,y) = (1/sqrt(c)) * acosh(1 + 2c * ||x - y||^2 / ((1 - c||x||^2)(1 - c||y||^2)))

    说明：
    - 支持 (N,D) vs (M,D) 返回 (N,M) 距离矩阵；
      若 y 的形状与 x 相同且都是 (N,D)，也会返回 (N,N) 的两两距离矩阵（常用于 InfoNCE）。
    - 对 (1 - c||x||^2)、(1 - c||y||^2) 以及 acosh 入参做 clamp，增强数值稳定性。
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x)
    if not torch.is_tensor(y):
        y = torch.tensor(y)

    dtype = x.dtype
    device = x.device
    y = y.to(device=device, dtype=dtype)

    c = torch.as_tensor(c, device=device, dtype=dtype).clamp_min(eps)

    # 保证为二维 (N,D), (M,D)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if y.dim() == 1:
        y = y.unsqueeze(0)

    # (N,1), (1,M)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True).transpose(0, 1)

    # 两两欧氏距离平方 (N,M)
    diff2 = (x.unsqueeze(1) - y.unsqueeze(0)).pow(2).sum(dim=-1).clamp_min(0.0)

    one = torch.tensor(1.0, device=device, dtype=dtype)
    cx = (one - c * x2).clamp_min(eps)  # (N,1)
    cy = (one - c * y2).clamp_min(eps)  # (1,M)
    denom = (cx * cy).clamp_min(eps)    # (N,M) via broadcast

    z = one + (2.0 * c) * diff2 / denom
    z = z.clamp_min(1.0 + 1e-7)         # acosh 定义域：>= 1

    # torch.acosh 兼容
    if hasattr(torch, "acosh"):
        acosh = torch.acosh
    else:
        def acosh(u):
            return torch.log(u + torch.sqrt((u - 1.0).clamp_min(0.0)) * torch.sqrt(u + 1.0))

    dist = acosh(z) / torch.sqrt(c)
    return dist
# ========= 新增函数结束 =========


class DenseAtt(nn.Module):
    """
    一个简单、稳定的图注意力模块（dense 形式）。
    给定切空间特征 x_tangent (N,d) 和邻接 adj (N,N)，
    计算行归一化的注意力矩阵 (N,N)，仅在有边处分配概率。

    关键稳定性处理：
      - 对非邻接位置填充一个足够小的负值(-1e9)，而不是 finfo.min
      - softmax 前做行最大值平移
      - 对“孤立点”（该行无邻居）补自环，避免全 -inf
      - 注意力乘 adj 后再次行归一化（若 adj 有权重）
    """
    def __init__(self, in_features: int, dropout: float = 0.0):
        super().__init__()
        self.q = nn.Linear(in_features, in_features, bias=False)
        self.k = nn.Linear(in_features, in_features, bias=False)
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.q.weight, gain=math.sqrt(2))
        init.xavier_uniform_(self.k.weight, gain=math.sqrt(2))

    def forward(self, x_tangent: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x_tangent: [N, d]
        adj: [N, N] (dense)。若传入的是稀疏邻接，请在外部 to_dense() 再调用。
        返回：注意力矩阵 [N, N]，每行在邻居上 softmax，非邻居为 0。
        """
        assert adj.dim() == 2 and adj.size(0) == adj.size(1), "adj must be [N,N] dense tensor"
        if not torch.is_floating_point(adj):
            adj = adj.float()

        N, d = x_tangent.shape
        q = self.q(x_tangent)                # [N, d]
        k = self.k(x_tangent)                # [N, d]
        scores = (q @ k.t()) / math.sqrt(d)  # [N, N]

        mask = (adj > 0)
        very_neg = torch.tensor(-1e9, dtype=scores.dtype, device=scores.device)
        scores = scores.masked_fill(~mask, very_neg)

        # 给没有邻居的行补自环（置 0 分数，确保 softmax 有有限值）
        no_neighbor = ~mask.any(dim=1)  # [N]
        if no_neighbor.any():
            idx = torch.arange(N, device=scores.device)
            scores[idx[no_neighbor], idx[no_neighbor]] = 0.0
            mask[idx[no_neighbor], idx[no_neighbor]] = True  # 维持后续乘权一致性

        # 数值稳定 softmax：行最大值平移
        scores = scores - scores.max(dim=1, keepdim=True).values
        att = torch.softmax(scores, dim=1)   # 行归一化（仅在邻居上有概率）
        att = F.dropout(att, p=self.dropout, training=self.training)

        # 如果 adj 有权重，乘权后再二次归一化，保持行和为 1
        att = att * adj
        row_sum = att.sum(dim=1, keepdim=True).clamp_min(1e-15)
        att = att / row_sum
        return att


class HypLinear(nn.Module):
    """
    Hyperbolic linear layer.
    依赖 manifold 提供：
      - mobius_matvec(weight, x, c)
      - proj(x, c)
      - proj_tan0(u, c)
      - expmap0(u, c)
      - mobius_add(x, y, c)
    """
    def __init__(self, manifold, in_features, out_features, c, dropout: float = 0.0, use_bias: bool = True):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout

        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if use_bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=math.sqrt(2))
        if self.bias is not None:
            init.constant_(self.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        drop_weight = F.dropout(self.weight, self.dropout, training=self.training)
        mv = self.manifold.mobius_matvec(drop_weight, x, self.c)
        res = self.manifold.proj(mv, self.c)
        if self.bias is not None:
            bias_tan0 = self.manifold.proj_tan0(self.bias.view(1, -1), self.c)
            hyp_bias = self.manifold.expmap0(bias_tan0, self.c)
            hyp_bias = self.manifold.proj(hyp_bias, self.c)
            res = self.manifold.mobius_add(res, hyp_bias, c=self.c)
            res = self.manifold.proj(res, self.c)
        return res

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, c={self.c}'


class HypAgg(nn.Module):
    """
    Hyperbolic aggregation layer.
    依赖 manifold 提供：
      - logmap0(x, c)
      - expmap0(u, c)
      - logmap(p, x, c)   # 基点 p，目标 x → 切向量（位于 p 的切空间）
      - expmap(u, p, c)   # 基点 p，切向量 u → 从 p 沿 u 指数映射回流形
      - proj(x, c)
    """
    def __init__(self, manifold, c, in_features, dropout: float = 0.0, use_att: bool = False, local_agg: bool = False):
        super().__init__()
        self.manifold = manifold
        self.c = c
        self.in_features = in_features
        self.dropout = dropout
        self.use_att = use_att
        self.local_agg = local_agg
        if self.use_att:
            self.att = DenseAtt(in_features, dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: [N, d] 超曲空间中的点
        adj: [N, N] 可以为 dense 或 sparse
        返回：聚合后的超曲点 [N, d]
        """
        # 先拉到原点切空间
        x_tangent = self.manifold.logmap0(x, c=self.c)  # [N, d]

        if self.use_att:
            # 注意力分支：DenseAtt 要求 dense 邻接
            if adj.is_sparse:
                adj_dense = adj.to_dense()
            else:
                adj_dense = adj

            if self.local_agg:
                # 逐节点：在各自的切空间（以节点 i 为基点）构造邻居位移，再加权求和
                # x_local_tangent[i, j, :] = logmap(base=x[i], target=x[j])
                N = x.size(0)
                x_local_tangent = []
                for i in range(N):
                    x_local_tangent.append(self.manifold.logmap(x[i], x, c=self.c))  # [N, d]
                x_local_tangent = torch.stack(x_local_tangent, dim=0)  # [N, N, d]

                adj_att = self.att(x_tangent, adj_dense)               # [N, N]
                support_t = torch.sum(adj_att.unsqueeze(-1) * x_local_tangent, dim=1)  # [N, d]

                # 关键：expmap(切向量, 基点, c)
                out = self.manifold.expmap(support_t, x, c=self.c)
                out = self.manifold.proj(out, c=self.c)
                return out
            else:
                adj_att = self.att(x_tangent, adj_dense)               # [N, N]
                support_t = torch.matmul(adj_att, x_tangent)           # [N, d]
        else:
            # 无注意力：原点切空间求和（支持稀疏/稠密）
            if adj.is_sparse:
                # --- 关键修复：禁用 autocast + 升到 float32 做 spmm ---
                try:
                    from torch.amp import autocast as _autocast
                    dev_type = "cuda" if x_tangent.is_cuda else "cpu"
                except Exception:
                    # 兼容旧版 torch
                    class _DummyAutocast:
                        def __call__(self, *args, **kwargs):
                            class _Ctx:
                                def __enter__(self2): return None
                                def __exit__(self2, exc_type, exc, tb): return False
                            return _Ctx()
                    _autocast = _DummyAutocast()
                    dev_type = "cuda" if x_tangent.is_cuda else "cpu"

                with _autocast(enabled=False, device_type=dev_type):
                    adj32 = adj.coalesce().float()
                    xt32  = x_tangent.to(torch.float32)
                    # 注意：在一些版本中 torch.spmm 等价于 torch.sparse.mm
                    support_t32 = torch.sparse.mm(adj32, xt32)         # [N, d] float32
                support_t = support_t32.to(x_tangent.dtype)            # 回到原 dtype（fp16/bf16/float32）
            else:
                support_t = adj @ x_tangent                            # [N, d]

        # 从原点切空间回到流形
        out = self.manifold.expmap0(support_t, c=self.c)
        out = self.manifold.proj(out, c=self.c)
        return out

    def extra_repr(self):
        return f'c={self.c}, use_att={self.use_att}, local_agg={self.local_agg}'


class HypAct(nn.Module):
    """
    Hyperbolic activation layer.
    在 c_in 的原点切空间做欧式激活，再映回 c_out。
    依赖 manifold：
      - logmap0, proj_tan0, expmap0, proj
    """
    def __init__(self, manifold, c_in, c_out, act: nn.Module):
        super().__init__()
        self.manifold = manifold
        self.c_in = c_in
        self.c_out = c_out
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_logmap0 = self.manifold.logmap0(x, c=self.c_in)
        xt = self.act(x_logmap0)                  # 注意：不要 in-place
        xt = self.manifold.proj_tan0(xt, c=self.c_out)
        xt = self.manifold.expmap0(xt, c=self.c_out)
        return self.manifold.proj(xt, c=self.c_out)

    def extra_repr(self):
        return f'c_in={self.c_in}, c_out={self.c_out}'


class HyperbolicGraphConvolution(nn.Module):
    """
    Hyperbolic graph convolution layer:
      h <- HypLinear -> HypAgg -> HypAct
    """
    def __init__(self, manifold, in_features, out_features, c_in, c_out,
                 dropout: float = 0.0, act: nn.Module = nn.ReLU(),
                 use_bias: bool = True, use_att: bool = False, local_agg: bool = False):
        super().__init__()
        self.linear = HypLinear(manifold, in_features, out_features, c_in, dropout, use_bias)
        self.agg = HypAgg(manifold, c_in, out_features, dropout, use_att, local_agg)
        self.hyp_act = HypAct(manifold, c_in, c_out, act)

    def forward(self, input):
        x, adj = input
        h = self.linear(x)
        h = self.agg(h, adj)
        h = self.hyp_act(h)
        return h, adj
