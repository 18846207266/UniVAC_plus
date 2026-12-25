# -*- coding: utf-8 -*-
"""判据特征可视化 + 阈值标定建议。

作用：把 stiffness_features.compute_sequence() 算出的 f^stiff 画成时间线，
并按规则文档 4.4 节给出各阈值的分位数标定建议（不是最终定值，是标定依据）。

三种数据源：
    python plot_stiffness.py --demo                     # 内置"健康→屈服"示意序列（无需数据）
    python plot_stiffness.py --hdf5 <episode.hdf5>     # 从 HDF5 读（自动调 hdf5_adapter）
    python plot_stiffness.py --csv  <file.csv>          # 从 CSV 读（列名 F_n,F_t,x_n,u_marker,mu_s）

产出：UniVTAC_判据曲线.png + 控制台的阈值标定建议。
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _fp in (r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
    if os.path.exists(_fp):
        font_manager.fontManager.addfont(_fp)
        matplotlib.rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=_fp).get_name(), 'DejaVu Sans']
        break
matplotlib.rcParams['axes.unicode_minus'] = False
from stiffness_features import compute_sequence

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'UniVTAC_判据曲线.png')


def demo_sequence(T=90):
    """构造覆盖三类失效的示意轨迹：健康 → 屈服 → 卡阻 → 滑移。

    分段设计（阈值敏感性分析需要三类都被覆盖，否则 jam/slip 恒为 0 看不出敏感性）：
      t<38      健康：力随压入线性涨，η≈1
      38<=t<58  屈服：压入加快但力涨得慢 → κ、η 跌落，Δx_n 仍 > eps
      58<=t<74  卡阻：力陡涨而压入几乎停住 → ρ 突增、|Δx_n|≈0 连续多帧
      t>=74     滑移：切向力冲高越过 μ_s·F_n 摩擦锥，marker 漂移放大
    """
    t = np.arange(T)
    x = np.empty(T); F = np.empty(T); Ft = np.empty(T); um = np.empty(T)
    for i in t:
        if i < 38:
            x[i] = 2.5 + 0.06 * i
            F[i] = 5.0 + 0.42 * i
            Ft[i] = 0.8 + 0.03 * i
            um[i] = 0.05 + 0.002 * i
        elif i < 58:                       # 屈服段
            x[i] = 4.78 + 0.16 * (i - 38)
            F[i] = 20.96 + 0.10 * (i - 38)
            Ft[i] = 1.94 + 0.02 * (i - 38)
            um[i] = 0.13 + 0.004 * (i - 38)
        elif i < 74:                       # 卡阻段：压入停滞、力陡涨
            x[i] = 7.98                       # 压入完全停滞（Δx_n=0 < eps_x）
            F[i] = 22.96 + 1.6 * (i - 58)
            Ft[i] = 2.34 + 0.05 * (i - 58)
            um[i] = 0.21 + 0.004 * (i - 58)
        else:                              # 滑移段：Ft/(μ·Fn) 越过 1
            x[i] = 8.00 + 0.02 * (i - 74)
            F[i] = 48.56 + 0.2 * (i - 74)
            Ft[i] = 3.14 + 4.2 * (i - 74)
            um[i] = 0.28 + 0.09 * (i - 74)
    return F, Ft, x, um, 0.62


def from_hdf5(path):
    from hdf5_adapter import load_episode
    ep = load_episode(path)
    miss = [k for k in ('F_n', 'F_t', 'x_n', 'u_marker') if ep.get(k) is None]
    if miss:
        raise SystemExit('缺少列 ' + str(miss) + '；Tier 0 官方数据预期会缺这些，'
                         '需先做 Tier 1 落盘，或改用 --demo / --csv')
    mu = ep.get('mu_s')
    mu = float(mu) if mu is not None else None
    return ep['F_n'], ep['F_t'], ep['x_n'], ep['u_marker'], mu


def from_csv(path):
    import pandas as pd
    d = pd.read_csv(path)
    mu = float(d['mu_s'].iloc[0]) if 'mu_s' in d else None
    um = d[['u_x', 'u_y']].to_numpy() if 'u_x' in d else np.zeros((len(d), 2))
    return d['F_n'].to_numpy(), d['F_t'].to_numpy(), d['x_n'].to_numpy(), um, mu


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--demo', action='store_true')
    src.add_argument('--hdf5')
    src.add_argument('--csv')
    ap.add_argument('--W', type=int, default=4)
    ap.add_argument('--mu-s', type=float, default=None,
                    help='覆盖数据里的 mu_s；不给则用 mu-free 的 marker 路')
    a = ap.parse_args()

    if a.demo:
        F, Ft, x, um, mu = demo_sequence()
        title = '示意序列：健康接触 → 刚度衰减 → 逼近屈服'
    elif a.hdf5:
        F, Ft, x, um, mu = from_hdf5(a.hdf5)
        title = 'HDF5: ' + os.path.basename(a.hdf5)
    else:
        F, Ft, x, um, mu = from_csv(a.csv)
        title = 'CSV: ' + os.path.basename(a.csv)
    if a.mu_s is not None:
        mu = a.mu_s
    um = np.asarray(um, dtype=float)
    if um.ndim == 1:
        um = um[:, None]

    f, auxs = compute_sequence(F, Ft, x, um, mu_s=mu, W=a.W)
    names = ['kappa', 'eta', 'rho', 'zeta', 'dx_n']
    T = len(f)

    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    fig.suptitle(title, fontsize=13)
    for i, (ax, nm) in enumerate(zip(axes, names)):
        ax.plot(f[:, i], lw=1.6, color=['#185FA5', '#BA7517', '#1D9E75', '#A32D2D', '#5F5E5A'][i])
        ax.set_ylabel(nm, fontsize=10)
        ax.grid(alpha=0.3)
        valid = np.array([q.get('mask_valid', True) for q in auxs])
        if (~valid).any():
            ax.scatter(np.where(~valid)[0], f[~valid, i], s=12, c='#888780', zorder=3,
                       label='mask_valid=False' if i == 0 else None)
    axes[0].legend(fontsize=8, loc='upper right')
    axes[-1].set_xlabel('仿真步 t')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUT, dpi=130)
    print('PNG written:', OUT)

    # ---- 阈值标定建议（4.4 节的标定方法）
    print('\n=== 阈值标定建议（基于分位数，非最终定值）===')
    k, eta, rho, zeta, dx = [f[:, i] for i in range(5)]
    warm = [q.get('warmup', False) for q in auxs]
    valid = np.array([not w for w in warm])
    if valid.sum() == 0:
        print('有效帧不足，无法给建议'); return
    k, eta, rho, zeta = [v[valid] for v in (k, eta, rho, zeta)]
    print(f'  有效帧 {valid.sum()}/{T}（前 W 帧 warmup 排除）')
    print(f'  eta_thr : 健康段 eta 的 P5={np.percentile(eta, 5):.3f}，'
          f'建议取 0.3~0.5（样例健康 0.81 / 屈服 0.20）')
    print(f'  rho_thr : 健康帧 rho 的 P99={np.percentile(rho, 99):.3f}，建议取 2~3')
    print(f'  zeta_thr: 1.0（力比路正好对应出摩擦锥）；marker 路 d0 由单步名义位移定')
    print(f'  F_lim   : 成功轨迹 F_n 的 P95={np.percentile(F, 95):.3f}（刚体代理屈服用力上限）')
    print(f'  eps_x   : 由 qpos 分辨率与 FK 数值精度定，建议 1e-3 mm 量级')
    print(f'  eta 最小值 {eta.min():.3f}，最大值 {eta.max():.3f} → '
          f'{"曲线存在明显跌落，物理先验有效" if eta.max() - eta.min() > 0.3 else "跌落不明显，需检查 W 或数据"}')


if __name__ == '__main__':
    main()
