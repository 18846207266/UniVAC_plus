# -*- coding: utf-8 -*-
"""创新点①三阶段课程学习：本机 CPU 跑通骨架。

  阶段1 自监督预训练  L_rec + beta*L_KL，beta 从 0 退火到 1（防后验塌缩）
  阶段2 风险头+校准   冻结 q_phi/p_theta，只训 r_theta，focal loss，温度缩放 + ECE
  阶段3 端到端微调     解冻全部，小 lr 联合 L_rec+beta*L_KL+gamma*L_CE，OOD 压测 Σ 膨胀

    python train_innov1.py                 # 默认小样本快速跑通（约十几秒）
    python train_innov1.py --epochs 60    # 更充分
    python train_innov1.py --out-dir ./ckpt_innov1

数据是**合成时序**（低维物理量 + 判据特征 + 三类失效标签），只用于验证
换真实 𝓓：把 make_synth 换成 hdf5_adapter + stiffness_features 的输出即可。
"""
from __future__ import annotations
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # F:/COONDA 的 MKL+libiomp 重复加载
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import numpy as np
import torch
from world_model import LBTWM, parts, set_trainable


# ---------------------------------------------------------------- 合成数据
def make_synth(n_tr=64, n_va=16, n_ood=16, T=30, obs_dim=10, act_dim=2, seed=0):
    """生成一个可学习的接触动力学：隐状态 z* 驱动观测，标签由 z* 的语义方向决定。"""
    rng = np.random.default_rng(seed)

    def gen(n, ood=False):
        zs = np.zeros((n, T, 4))
        zs[:, 0] = rng.normal(0, 1, (n, 4))
        for t in range(1, T):
            zs[:, t] = 0.85 * zs[:, t - 1] + 0.15 * rng.normal(0, 1, (n, 4))
        # W 固定，观测 = 线性投影 z* + 噪声；判据特征放在后 5 维
        W = rng.normal(0, 0.8, (4, obs_dim))
        o = zs @ W + rng.normal(0, 0.08, (n, T, obs_dim))
        o[:, :, 5] = np.abs(o[:, :, 5])          # kappa-like：非负
        o[:, :, 6] = np.clip(o[:, :, 6], 0, 1)   # eta-like：0~1
        u = rng.normal(0, 0.3, (n, T, act_dim))
        # 三类失效标签由隐状态语义方向决定（可学习）
        logits = np.stack([zs[:, :, 0] - 1.2, zs[:, :, 1] + 0.9, zs[:, :, 2] * 0.8 - 0.6], -1)
        y = (logits > 0).astype(np.float32)
        if ood:  # OOD：分布平移 + 尺度放大（模拟未见材料）
            o = o * 1.8 + 0.9
            y = (logits > 0.3).astype(np.float32)
        return (torch.tensor(o, dtype=torch.float32),
                torch.tensor(u, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32))

    return gen(n_tr), gen(n_va), gen(n_ood, ood=True)


def ece(probs, labels, bins=10):
    """校准误差 ECE（越小越好）。"""
    p, y = probs.detach().numpy().ravel(), labels.numpy().ravel()
    e = 0.0
    for i in range(bins):
        m = (p >= i / bins) & (p < (i + 1) / bins)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def auc(probs, labels):
    """简易 AUC（Mann-Whitney），避免引入 sklearn。"""
    p, y = probs.detach().numpy().ravel(), labels.numpy().ravel()
    pos, neg = p[y > 0.5], p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return float((pos[:, None] > neg[None, :]).mean())


def batches(data, bs=16, shuffle=True):
    o, u, y = data
    idx = np.random.permutation(len(o)) if shuffle else np.arange(len(o))
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield o[j], u[j], y[j]


def sigma_mean(model, data):
    """OOD 压测：信念方差 Σ 的平均 trace（对角线元素和）。"""
    o, u, _ = data
    with torch.no_grad():
        out = model(o, u)
        return torch.exp(out['lv']).sum(-1).mean().item()


@torch.no_grad()
def evaluate(model, data, T=1.0):
    """T 为阶段2 标定出的温度缩放系数；传入后 AUC/ECE/p_fail 都用校准后的概率。

    之前只打印 T* 却没把它用到评估上，属于实现疏漏，这里补上。
    """
    o, u, y = data
    out = model(o, u)
    lr_, lk, lc = model.losses(out, o, y)
    p = torch.sigmoid(out['risk_logit'] / T)
    return dict(L_rec=lr_.item(), L_kl=lk.item(), L_ce=lc.item(),
                AUC=auc(p, y), ECE=ece(p, y),
                p_fail=p.mean().item(),
                Sigma=torch.exp(out['lv']).sum(-1).mean().item())


# ---------------------------------------------------------------- 三阶段
def stage1(model, tr, va, epochs, beta_target=1.0):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    hist = []
    for ep in range(epochs):
        beta = beta_target * min(1.0, ep / max(1, epochs * 0.6))   # 0 → β_target 退火
        model.train(); tot = 0.0
        for o, u, y in batches(tr):
            opt.zero_grad()
            lr_, lk, _ = model.losses(model(o, u), o)
            loss = lr_ + beta * lk
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item()
        hist.append(tot)
    print(f'  阶段1 loss {hist[0]:.4f} → {hist[-1]:.4f}  (β 退火到 {beta_target})')
    return hist


def stage2(model, tr, va, epochs):
    set_trainable(model, 'r')
    # 失效帧稀疏 → focal loss + pos_weight
    _, _, y = tr
    pos = y.reshape(-1, 3).sum(0); neg = len(y.reshape(-1, 3)) - pos
    pw = torch.clamp(neg / pos.clamp(min=1), max=8.0)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    for ep in range(epochs):
        model.train()
        for o, u, yb in batches(tr):
            opt.zero_grad()
            _, _, lc = model.losses(model(o, u), o, yb, focal_gamma=2.0, pos_weight=pw)
            lc.backward(); opt.step()
    # 温度缩放校准：在 val 上网格搜 T
    best, bestT = 1e9, 1.0
    ov, uv, yv = va
    with torch.no_grad():
        logit = model(ov, uv)['risk_logit']
    for T_ in np.arange(0.5, 3.01, 0.1):
        e = ece(torch.sigmoid(logit / T_), yv)
        if e < best: best, bestT = e, T_
    bestT = round(float(bestT), 2)
    ev = evaluate(model, va)
    print(f'  阶段2 AUC={ev["AUC"]:.3f}  ECE={ev["ECE"]:.3f} → 温度缩放 T*={bestT}, ECE≈{best:.3f}')
    return dict(T=bestT, pos_weight=pw.tolist())


def stage3(model, tr, va, epochs, gamma=1.0, beta=1.0, ood=None, ood_aware=False):
    """阶段3：解冻全部，小 lr 联合微调。

    ood_aware=True 时启用"OOD 暴露 + 高熵正则"：用少量 OOD 样本鼓励信念方差
    在分布外样本上放大（L_ood = mean(relu(margin - logvar))），并在 OOD 上算 CE。
    注意：这属于 **OOD exposure**，不是纯无监督；若坚持"完全没见过 OOD"，
    应改用深度集成/温度标定来估计认知不确定度，此处把选择显式化。
    """
    set_trainable(model, 'all')
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    for ep in range(epochs):
        model.train()
        for o, u, y in batches(tr):
            opt.zero_grad()
            lr_, lk, lc = model.losses(model(o, u), o, y)
            loss = lr_ + beta * lk + gamma * lc
            if ood_aware and ood is not None:
                oo, ou, oy = ood
                idx = np.random.choice(len(oo), size=min(8, len(oo)), replace=False)
                out_o = model(oo[idx], ou[idx])
                # 鼓励 OOD 上 logvar 高于 margin（即 Σ 膨胀），并让风险概率升高
                margin = float(torch.exp(model(*[va[0][:1], va[1][:1]])['lv']).mean().item())
                L_ood = torch.relu(float(np.log(max(margin, 1e-3))) - out_o['lv']).mean()
                _, _, lc_o = model.losses(out_o, oo[idx], oy[idx])
                loss = loss + 0.5 * L_ood + 0.3 * lc_o
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return evaluate(model, va)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--out-dir', default='./ckpt_innov1')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ood-aware', action='store_true',
                    help='阶段3 启用 OOD 暴露+高熵正则（会使 Σ 在 OOD 上膨胀，但属于看过 OOD）')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(4)                    # 不占满 CPU
    os.makedirs(a.out_dir, exist_ok=True)

    tr, va, ood = make_synth(seed=a.seed)
    model = LBTWM(obs_dim=tr[0].shape[-1], act_dim=tr[1].shape[-1], z_dim=16, hid=32, rollout_K=3)
    print(f'模型参数量 {sum(p.numel() for p in model.parameters())}  |  '
          f'训练数据 {tuple(tr[0].shape)} / val {tuple(va[0].shape)} / OOD {tuple(ood[0].shape)}')

    print('\n[基线] 训练前：', {k: round(v, 3) for k, v in evaluate(model, va).items()})
    sig_in_before = sigma_mean(model, va)

    print('\n阶段 1 · 自监督预训练（只用 o_t/u_t，不碰 y_t）')
    set_trainable(model, 'qp'); h1 = stage1(model, tr, va, a.epochs)

    print('阶段 2 · 冻结 q_φ/p_θ，只训 r_θ + 温度缩放校准')
    cal = stage2(model, tr, va, max(10, a.epochs // 2))

    print('阶段 3 · 解冻全部，小 lr 联合微调 + OOD 压测' +
          ('（启用 OOD 暴露+高熵正则）' if a.ood_aware else ''))
    ev_raw = stage3(model, tr, va, max(10, a.epochs // 2), ood=ood, ood_aware=a.ood_aware)
    Tstar = cal['T']
    ev = evaluate(model, va, T=Tstar)          # 用标定出的温度评估
    print('  阶段3 val（未校准）：', {k: round(v, 3) for k, v in ev_raw.items()})
    print(f'  阶段3 val（T*={Tstar} 校准后）：', {k: round(v, 3) for k, v in ev.items()})

    sig_in = sigma_mean(model, va); sig_ood = sigma_mean(model, ood)
    with torch.no_grad():
        p_in = torch.sigmoid(model(va[0], va[1])['risk_logit'] / Tstar).mean().item()
        p_ood = torch.sigmoid(model(ood[0], ood[1])['risk_logit'] / Tstar).mean().item()
    print(f'\n[OOD 压测] Σ: in={sig_in:.3f} → ood={sig_ood:.3f} '
          f'({"膨胀 ✓" if sig_ood > sig_in else "未膨胀 ✗"})')
    print(f'            p_fail: in={p_in:.3f} → ood={p_ood:.3f} '
          f'({"升高 ✓" if p_ood > p_in else "未升高 ✗"})')
    print(f'  （训练前 Σ={sig_in_before:.3f}，供对照）')

    torch.save({'state': model.state_dict(), 'cal': cal, 'stage1_hist': h1},
               os.path.join(a.out_dir, 'innov1_synth.pt'))
    print('\n权重已存:', os.path.join(a.out_dir, 'innov1_synth.pt'))
    print('说明：合成数据仅验证"三阶段能收敛/Σ 在 OOD 上会膨胀/风险头学得动"，非真实实验结论。')


if __name__ == '__main__':
    main()
