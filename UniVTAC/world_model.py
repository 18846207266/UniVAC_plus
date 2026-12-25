# -*- coding: utf-8 -*-
"""创新点①：可学习信念式触觉世界模型（L-BTWM）的最小可跑实现。

三个网络（对应《UniVTAC_三创新点与研究方法.md》2.2 节）：
    q_phi   摊销推断网   GRU + 高斯头 → N(mu, diag sigma^2)，重参数化采 z
    p_theta 生成世界模型 先验 GRUCell(转移) + MLP 解码(观测)
    r_theta 三类风险头   MLP(z) → (p_yield, p_jam, p_slip)

损失（ELBO 的负号形式，2.8 节）：
    L_rec = MSE(ô_t, o_t) + 0.5 * rollout 的 K 步预测误差
    L_KL  = Σ_t KL( N(mu,lv) || N(mu_bar,lv_bar) )   对角高斯解析式
    L_CE  = 三类多标签二元交叉熵（可切 focal 应对类别不平衡）
    L     = L_rec + beta*L_KL + gamma*L_CE

设计上是"骨架"：维度可配、无外部依赖、CPU 可跑；换真实 𝓓 时只需把
o_t / u_t / y_t 换成 hdf5_adapter 的输出即可。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def reparam(mu, logvar):
    """z = mu + sigma*eps，让采样可导。"""
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)


def kl_diag_gauss(mu, logvar, mu_bar, logvar_bar):
    """KL( N(mu,diag σ²) || N(mu_bar,diag σ̄²) ) 解析式，返回 (B,T)。"""
    var, var_bar = torch.exp(logvar), torch.exp(logvar_bar)
    return 0.5 * (logvar_bar - logvar + (var + (mu - mu_bar) ** 2) / var_bar - 1.0).sum(-1)


class LBTWM(nn.Module):
    def __init__(self, obs_dim=10, act_dim=2, z_dim=16, hid=32, rollout_K=3):
        super().__init__()
        self.obs_dim, self.act_dim, self.z_dim, self.K = obs_dim, act_dim, z_dim, rollout_K
        self.hid = hid
        # q_phi：GRU 递推 + 高斯头
        self.enc = nn.GRU(obs_dim + act_dim, hid, batch_first=True)
        self.q_head = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 2 * z_dim))
        # p_theta：转移先验（GRUCell 便于 rollout 递推）+ 观测解码
        self.prior_cell = nn.GRUCell(z_dim + act_dim, hid)
        self.prior_head = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 2 * z_dim))
        self.dec = nn.Sequential(nn.Linear(z_dim, hid), nn.Tanh(), nn.Linear(hid, obs_dim))
        # r_theta：三类失效风险头（输出 logit）
        self.risk = nn.Sequential(nn.Linear(z_dim, hid), nn.Tanh(), nn.Linear(hid, 3))

    def prior_step(self, z_prev, u, hbar):
        """单步转移先验，teacher forcing 与 rollout 共用。"""
        hbar = self.prior_cell(torch.cat([z_prev, u], -1), hbar)
        m, l = self.prior_head(hbar).chunk(2, -1)
        return m, l, hbar

    def forward(self, o, u_prev, K=None):
        """o:(B,T,obs) u_prev:(B,T,act) → 三项损失所需的全部中间量。"""
        B, T, D = o.shape
        K = K or self.K
        # --- 后验 q_phi
        h, _ = self.enc(torch.cat([o, u_prev], -1))
        mu, lv = self.q_head(h).chunk(2, -1)
        z = reparam(mu, lv)
        o_hat, risk_logit = self.dec(z), self.risk(z)
        # --- 先验 p_theta（teacher forcing：用上一步后验 z 作输入）
        z_in = torch.cat([torch.zeros(B, 1, self.z_dim), z[:, :-1]], 1)
        hbar = torch.zeros(B, self.hid)
        mu_b, lv_b = [], []
        for t in range(T):
            m, l, hbar = self.prior_step(z_in[:, t], u_prev[:, t], hbar)
            mu_b.append(m); lv_b.append(l)
        mu_b, lv_b = torch.stack(mu_b, 1), torch.stack(lv_b, 1)
        # --- 多步 rollout：从 n=T-K 个起点各推 K 步
        n = T - K
        roll = None
        if n > 0:
            u_fut = u_prev[:, :n].unsqueeze(2).expand(-1, -1, K, -1).reshape(B * n, K, self.act_dim)
            z_r = z[:, :n].reshape(B * n, self.z_dim)
            h_r = torch.zeros(B * n, self.hid)
            zs = []
            for k in range(K):
                m, l, h_r = self.prior_step(z_r, u_fut[:, k], h_r)
                z_r = reparam(m, l)
                zs.append(self.dec(z_r))
            roll = torch.stack(zs, 1)                       # (B*n, K, obs)
        return dict(mu=mu, lv=lv, z=z, o_hat=o_hat, risk_logit=risk_logit,
                    p_risk=torch.sigmoid(risk_logit), mu_b=mu_b, lv_b=lv_b, roll=roll)

    @staticmethod
    def losses(out, o, y=None, focal_gamma=0.0, pos_weight=None):
        """返回 (L_rec, L_kl, L_ce)，均为标量。"""
        L_rec = F.mse_loss(out['o_hat'], o)
        if out['roll'] is not None:
            B, T, D = o.shape
            K = out['roll'].shape[1]
            n = T - K
            tgt = torch.stack([o[:, t + 1:t + 1 + K] for t in range(n)], 1)   # (B,n,K,D)
            pred = out['roll'].view(B, n, K, D)
            L_rec = L_rec + 0.5 * F.mse_loss(pred, tgt)
        L_kl = kl_diag_gauss(out['mu'], out['lv'], out['mu_b'], out['lv_b']).mean()
        L_ce = torch.zeros((), device=o.device)
        if y is not None:
            w = pos_weight if pos_weight is not None else torch.ones(3, device=o.device)
            bce = F.binary_cross_entropy_with_logits(out['risk_logit'], y, pos_weight=w, reduction='none')
            if focal_gamma > 0:
                pt = torch.exp(-bce)
                bce = (1 - pt) ** focal_gamma * bce
            L_ce = bce.mean()
        return L_rec, L_kl, L_ce


def parts(model):
    """返回 (q_phi, p_theta, r_theta) 三个参数组，便于按阶段冻结/解冻。"""
    q = list(model.enc.parameters()) + list(model.q_head.parameters())
    p = list(model.prior_cell.parameters()) + list(model.prior_head.parameters()) + list(model.dec.parameters())
    r = list(model.risk.parameters())
    return q, p, r


def set_trainable(model, which):
    """which: 'qp' | 'r' | 'all'。冻结时不关 dropout/BN（本模型没有）。"""
    q, p, r = parts(model)
    for g in (q + p + r):
        g.requires_grad_(False)
    for g in {'qp': q + p, 'r': r, 'all': q + p + r}[which]:
        g.requires_grad_(True)
