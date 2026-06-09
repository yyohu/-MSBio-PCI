# hyperbolic_vae.py
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- 基础工具（Poincaré Ball，曲率 -c, c>0） --------------------

def _as_tensor_like(x: torch.Tensor, c) -> torch.Tensor:
    if isinstance(c, torch.Tensor):
        ct = c
    else:
        ct = torch.tensor(float(c), device=x.device, dtype=x.dtype)
    return ct

def proj(x: torch.Tensor, c, eps: float = 1e-5) -> torch.Tensor:
    """把点投影到半径 R=1/sqrt(c) 的球内边界内侧。"""
    ct = _as_tensor_like(x, c)
    sqrt_c = torch.sqrt(ct)
    norm = x.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-15)
    maxnorm = (1.0 - eps) / sqrt_c
    scale = torch.where(norm > maxnorm, maxnorm / norm, torch.ones_like(norm))
    return x * scale

def artanh(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(min=-1.0 + 1e-6, max=1.0 - 1e-6)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))

def expmap0(u: torch.Tensor, c) -> torch.Tensor:
    """指数映射（原点）。把切向量 u 映到超曲空间点。"""
    ct = _as_tensor_like(u, c)
    sqrt_c = torch.sqrt(ct)
    norm_u = u.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-15)
    factor = torch.tanh(sqrt_c * norm_u) / (sqrt_c * norm_u)
    x = factor * u
    return proj(x, ct)

def logmap0(x: torch.Tensor, c) -> torch.Tensor:
    """对数映射（原点）。把超曲空间点 x 拉回原点切空间。"""
    ct = _as_tensor_like(x, c)
    x = proj(x, ct)  # 先确保在球内
    sqrt_c = torch.sqrt(ct)
    norm_x = x.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-15)
    factor = artanh(sqrt_c * norm_x) / (sqrt_c * norm_x)
    return factor * x

# -------------------- 曲率封装 --------------------

class Curvature(nn.Module):
    """
    返回正曲率标量 c（代表 Poincaré Ball 半径 R=1/sqrt(c)）。
    """
    def __init__(self, c_init: float = 1.0, learnable: bool = False):
        super().__init__()
        c0 = torch.tensor(float(c_init))
        if learnable:
            self.c = nn.Parameter(c0)
        else:
            self.register_buffer("c", c0)

    def forward(self) -> torch.Tensor:
        # 始终返回正值，避免数值问题
        return torch.abs(self.c).clamp_min(1e-6)

# -------------------- 小型 MLP 构建 --------------------

def _mlp(d_in: int, d_hidden: int, n_layers: int, d_out: int = None, dropout: float = 0.0):
    layers = []
    last = d_in
    for _ in range(max(0, n_layers - 1)):
        layers += [nn.Linear(last, d_hidden), nn.GELU(), nn.Dropout(dropout)]
        last = d_hidden
    if d_out is None:
        d_out = d_hidden
    layers += [nn.Linear(last, d_out)]
    return nn.Sequential(*layers)

# -------------------- VAE 编码器/解码器 --------------------

class HyperbolicEncoder(nn.Module):
    """
    把输入 x（视为原点切空间的欧式向量）编码成：
      - 超曲 latent z_v（位于 Poincaré Ball 上）
      - mu, logvar（均在原点切空间）
    """
    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int,
                 curvature: Curvature, dropout: float = 0.0):
        super().__init__()
        self.curvature = curvature
        self.backbone = _mlp(in_dim, hidden_dim, n_layers, hidden_dim, dropout)
        self.mu_head = nn.Linear(hidden_dim, hidden_dim)
        self.logvar_head = nn.Linear(hidden_dim, hidden_dim)

    def _c(self, like: torch.Tensor) -> torch.Tensor:
        c = self.curvature()
        return _as_tensor_like(like, c)

    def forward(self, x: torch.Tensor):
        # x 作为切空间输入（与 train_unsup 的 recon 设计一致）
        h = self.backbone(x)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)

        # 采样切向量，再 expmap0 到流形得到 z_v
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z_t = mu + eps * std
        z_v = expmap0(z_t, self._c(x))
        return z_v, mu, logvar

class HyperbolicDecoder(nn.Module):
    """
    把超曲 latent z_v 解码为超曲空间重构 h_rec（目标是让 logmap0(h_rec,c) ≈ 原始欧式特征）。
    """
    def __init__(self, hidden_dim: int, out_dim: int, n_layers: int,
                 curvature: Curvature, dropout: float = 0.0):
        super().__init__()
        self.curvature = curvature
        # 在切空间解码：logmap0(z_v,c) -> MLP -> x_t（切向量） -> expmap0 回到流形
        self.backbone = _mlp(hidden_dim, hidden_dim, n_layers, out_dim, dropout)

    def _c(self, like: torch.Tensor) -> torch.Tensor:
        c = self.curvature()
        return _as_tensor_like(like, c)

    def forward(self, z_v: torch.Tensor) -> torch.Tensor:
        z_t = logmap0(z_v, self._c(z_v))
        x_t = self.backbone(z_t)
        h_rec = expmap0(x_t, self._c(z_v))
        return h_rec

# -------------------- 损失 --------------------

def features_recon_loss(h_rec: torch.Tensor, x_target_euclid: torch.Tensor, c) -> torch.Tensor:
    """
    在原点切空间做 MSE：
      目标是让 logmap0(h_rec,c) 逼近原始欧式特征（train_unsup 即是这样使用的）。
    """
    ct = _as_tensor_like(h_rec, c)
    pred_t = logmap0(h_rec, ct)
    return F.mse_loss(pred_t, x_target_euclid)

def vae_kld(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    标准 VAE KL：与 N(0,I) 的 KL，按特征维度求和后对样本取均值。
    """
    return 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu * mu - 1.0 - logvar, dim=-1))

__all__ = [
    "Curvature",
    "HyperbolicEncoder",
    "HyperbolicDecoder",
    "logmap0",
    "expmap0",
    "features_recon_loss",
    "vae_kld",
]
