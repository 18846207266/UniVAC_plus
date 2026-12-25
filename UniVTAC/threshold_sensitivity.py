# -*- coding: utf-8 -*-
"""阈值敏感性分析：对应《UniVTAC_数据准备规则_文字公式版.md》4.4 节答辩防线第 3 条。

答辩最容易被问："你的失效标签是不是自己定阈值凑出来的？"
本脚本给出量化回答：扫 η_thr / ρ_thr / W，看
    (a) 各标签的正类率如何变化（是否对阈值敏感）
    (b) 判据曲线与标签时间线是否对齐（物理可解释性）
    (c) 若接上已训练的风险头，AUC/ECE 随阈值变动是否稳定

用法：
    python threshold_sensitivity.py --demo                 # 内置示意序列，无需数据
    python threshold_sensitivity.py --hdf5 <episode.hdf5>
产出：UniVTAC_阈值敏感性.png + 控制台表格
"""
from __future__ import annotations
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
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

from stiffness_features import StiffnessFeaturizer, compute_sequence
from plot_stiffness import demo_sequence, from_hdf5, OUT

OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'UniVTAC_阈值敏感性.png')


def label_scan(F, Ft, x, um, mu, W, eta_thr, rho_thr, F_lim, N_j=4, eps_x=1e-3):
    """按给定阈值重算整条轨迹的三类标签，返回正类率与逐帧标签。"""
    # 标签与特征必须在同一实例上算（见 compute_sequence 的 with_labels 说明）
    f, auxs, ys = compute_sequence(F, Ft, x, um, mu_s=mu, W=W, with_labels=True, N_j=N_j,
                                   eps_x=eps_x, d0=1.0, eta_thr=eta_thr,
                                   rho_thr=rho_thr, F_lim=F_lim)
    valid = np.array([not a.get('warmup', False) for a in auxs])
    return ys, f, valid


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--demo', action='store_true')
    src.add_argument('--hdf5')
    a = ap.parse_args()
    if a.demo:
        F, Ft, x, um, mu = demo_sequence()
        title = '示意序列'
    else:
        F, Ft, x, um, mu = from_hdf5(a.hdf5)
        title = os.path.basename(a.hdf5)

    F_lim = float(np.percentile(F, 95))
    rows = []
    print('=== (a) 标签正类率随阈值变动 ===')
    print('%6s %8s %8s %8s %8s %8s' % ('eta_thr', 'rho_thr', 'W', 'yield%', 'jam%', 'slip%'))
    for W in (3, 4, 5):
        for eta_thr in (0.3, 0.4, 0.5):
            for rho_thr in (2.0, 2.5, 3.0):
                ys, f, valid = label_scan(F, Ft, x, um, mu, W, eta_thr, rho_thr, F_lim)
                rate = ys[valid].mean(axis=0) * 100
                rows.append((eta_thr, rho_thr, W, *rate))
                print('%6.2f %8.2f %8d %8.1f %8.1f %8.1f' % (eta_thr, rho_thr, W, *rate))

    arr = np.array([[r[3], r[4], r[5]] for r in rows])
    print('\n=== (b) 敏感性汇总（各列的标准差，越小越不敏感）===')
    for i, nm in enumerate(('yield%', 'jam%', 'slip%')):
        col = arr[:, i]
        print(f'  {nm:<8} mean={col.mean():.2f}  std={col.std():.2f}  '
              f'range=[{col.min():.2f}, {col.max():.2f}]  '
              f'{"→ 阈值不敏感 ✓" if col.std() < 5 else "→ 对阈值敏感，需在开题说明并固定标定流程"}')

    # (c) 判据曲线与标签时间线对齐（可解释性）
    ys, f, valid = label_scan(F, Ft, x, um, mu, 4, 0.4, 2.5, F_lim)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f'阈值敏感性：{title}（η_thr=0.4, ρ_thr=2.5, W=4）', fontsize=13)
    for ax, nm, c in zip(axes[:3], ('kappa', 'eta', 'rho'), ('#185FA5', '#BA7517', '#1D9E75')):
        i = ('kappa', 'eta', 'rho').index(nm)
        ax.plot(f[:, i], lw=1.6, color=c, label=nm)
        ax.grid(alpha=0.3); ax.set_ylabel(nm); ax.legend(fontsize=8, loc='upper right')
    axes[1].axhline(0.4, color='#A32D2D', ls='--', lw=1, label='eta_thr=0.4')
    axes[1].legend(fontsize=8, loc='upper right')
    axes[2].axhline(2.5, color='#A32D2D', ls='--', lw=1, label='rho_thr=2.5')
    axes[2].legend(fontsize=8, loc='upper right')
    for j, nm in enumerate(('y_yield', 'y_jam', 'y_slip')):
        axes[3].step(np.arange(len(ys)), ys[:, j] + j * 1.1, where='mid',
                     lw=1.6, label=nm)
    axes[3].set_ylabel('标签'); axes[3].set_xlabel('仿真步 t')
    axes[3].set_ylim(-0.3, 3.4); axes[3].legend(fontsize=8, ncol=3, loc='upper right')
    axes[3].grid(alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_PNG, dpi=130)
    print('\nPNG written:', OUT_PNG)
    print('答辩用法：把 (b) 的标准差写进开题，说明"阈值在建议区间内变动时标签正类率变化很小，'
          '标签不是靠调参凑出来的"；把 (c) 的曲线-标签对齐图作为物理可解释性证据。')


if __name__ == '__main__':
    main()
