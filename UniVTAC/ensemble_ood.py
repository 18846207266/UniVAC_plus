# -*- coding: utf-8 -*-
"""深度集成：用模型间分歧估计认知不确定度，验证"OOD 上 Σ 膨胀"的干净方案。

背景（见《本机准备_完成报告.md》第 3 节）：纯三阶段 ELBO 下单个模型的
logvar 会被 KL 项压向先验，OOD 上不自动膨胀。本脚本实现报告里标"推荐"的第 2 条路径：

    训练 M 个不同 seed 的 LBTWM（不改训练目标、不给 OOD 标签）
      → 信念均值 μ_m、偶然方差 σ²_m
      → 认知不确定度 epistemic = Var_m[ μ_m ]（模型间分歧）
      → 总不确定度 Σ_total = mean_m(σ²_m) + epistemic
      → 检验 OOD 上 epistemic 与 Σ_total 是否放大

优点：不需要 OOD 暴露、不需要改 ELBO，学术上比 --ood-aware 干净。

用法： python ensemble_ood.py --members 3 --epochs 30
"""
from __future__ import annotations
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # F:/COONDA 的 MKL+libiomp 重复加载
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import numpy as np
import torch

from world_model import LBTWM, set_trainable
from train_innov1 import make_synth, stage1, stage2, stage3, evaluate


def train_member(seed, tr, va, epochs):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(4)
    m = LBTWM(obs_dim=tr[0].shape[-1], act_dim=tr[1].shape[-1], z_dim=16, hid=32, rollout_K=3)
    set_trainable(m, 'qp');  stage1(m, tr, va, epochs)
    cal = stage2(m, tr, va, max(10, epochs // 2))
    stage3(m, tr, va, max(10, epochs // 2))
    return m, cal


@torch.no_grad()
def uncertainty(models, data):
    """返回 (epistemic, aleatoric, total, p_fail_mean, p_fail_std) 的标量统计。"""
    o, u, _ = data
    mus, ales, prs = [], [], []
    for m in models:
        m.eval()
        out = m(o, u)
        mus.append(out['mu'])
        ales.append(torch.exp(out['lv']))
        prs.append(out['p_risk'])
    mu = torch.stack(mus)          # (M,B,T,Z)
    ale = torch.stack(ales)        # (M,B,T,Z)
    pr = torch.stack(prs)          # (M,B,T,3)
    epi = mu.var(dim=0).sum(-1).mean().item()          # 认知：模型间分歧
    ale_m = ale.sum(-1).mean().item()                  # 偶然：平均方差
    return dict(epistemic=epi, aleatoric=ale_m, total=epi + ale_m,
                p_fail=pr.mean().item(), p_fail_std=pr.mean(dim=(0, 1, 2)).std().item())


def make_ood_more_fail(seed, n=16, T=30, obs_dim=10, act_dim=2):
    """真正独立的 OOD 样本：分布偏移更大 + 失效语义方向阈值下调（材料更脆/更软/高滑）。"""
    rng = np.random.default_rng(seed)
    zs = np.zeros((n, T, 4)); zs[:, 0] = rng.normal(0, 1, (n, 4))
    for t in range(1, T):
        zs[:, t] = 0.85 * zs[:, t - 1] + 0.15 * rng.normal(0, 1, (n, 4))
    W = rng.normal(0, 0.8, (4, obs_dim))
    o = zs @ W + rng.normal(0, 0.08, (n, T, obs_dim))
    o = o * 2.4 + 1.4                       # 比 OOD-A(1.8/0.9) 更大的分布偏移
    u = rng.normal(0, 0.3, (n, T, act_dim))
    logits = np.stack([zs[:, :, 0] - 1.2, zs[:, :, 1] + 0.9, zs[:, :, 2] * 0.8 - 0.6], -1)
    y = (logits > -0.6).astype(np.float32)  # 阈值下调 → 正类更多，失效更易发生
    return (torch.tensor(o, dtype=torch.float32),
            torch.tensor(u, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--members', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    tr, va, ood_strict = make_synth(seed=a.seed)
    # OOD-B：真正不同的分布外样本（更大分布偏移）+ 失效更容易发生（阈值下调）
    ood_easy = make_ood_more_fail(seed=a.seed + 99, n=16, T=tr[0].shape[1],
                                  obs_dim=tr[0].shape[-1], act_dim=tr[1].shape[-1])

    print(f'训练 {a.members} 个 seed 的集成成员（每个跑完整三阶段）...')
    models = [train_member(a.seed + i * 17, tr, va, a.epochs)[0] for i in range(a.members)]
    print('成员独立训练的 val AUC：',
          [round(evaluate(m, va)['AUC'], 3) for m in models])

    heads = [('in-distribution (val)', va),
             ('OOD-A 原合成设定(标签更严格)', ood_strict),
             ('OOD-B 更易失效设定', ood_easy)]
    res = {}
    print('\n%-34s %10s %10s %10s %10s' % ('数据集', 'epistemic', 'aleatoric', 'Σ_total', 'p_fail'))
    for name, d in heads:
        r = uncertainty(models, d); res[name] = r
        print('%-34s %10.4f %10.4f %10.4f %10.4f' %
              (name, r['epistemic'], r['aleatoric'], r['total'], r['p_fail']))

    base = res['in-distribution (val)']
    print('\n=== 结论 ===')
    for name in ('OOD-A 原合成设定(标签更严格)', 'OOD-B 更易失效设定'):
        r = res[name]
        print(f'{name}: 认知不确定度 {base["epistemic"]:.4f} → {r["epistemic"]:.4f} '
              f'({"放大 ✓" if r["epistemic"] > base["epistemic"] else "未放大 ✗"})，'
              f'Σ_total {base["total"]:.4f} → {r["total"]:.4f} '
              f'({"膨胀 ✓" if r["total"] > base["total"] else "未膨胀 ✗"})')

    print('\n注：之前"p_fail 未升高"部分源于合成 OOD 的标签设定 '
          '`(logits > 0.3)` 比 in 的 `(logits > 0)` 更严格 → 正类更少、'
          '与实际"OOD 材料更易失效"的物理直觉相反。OOD-B 用更合理的设定复核。'
          '真实数据上须用 domain randomization 的材料档位来定义 OOD，不能靠合成标签下结论。')


if __name__ == '__main__':
    main()
