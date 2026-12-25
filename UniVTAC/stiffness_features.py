# -*- coding: utf-8 -*-
"""切线刚度判据特征 f_t^stiff = [kappa, eta, rho, zeta, dx_n] 的确定性实现。

对应《UniVTAC_数据准备规则_文字公式版.md》第 3 节公式，训练/部署共用同一份代码。

两种用法：
  A) 作为库（在线，policy/stiffness_features.py）：
        from stiffness_features import StiffnessFeaturizer
        feat = StiffnessFeaturizer(W=4, eta_thr=0.4, rho_thr=2.5)
        f_t = feat.step(F_n=..., F_t=..., x_n=..., u_marker=..., mu_s=None)
  B) 作为离线批算脚本（先核对 HDF5 字段后接适配层）：
        python stiffness_features.py --self-test      # 用内置示意数据验证公式

设计约定：
  - mu_s 为可选；给不出时 zeta 自动退化为 mu-free 的 marker 路（部署期情形）。
  - 数值保护：|dx_n| < eps_x 时 kappa 沿用上一帧并置 mask_valid=False。
  - 无学习参数、无随机性；同一输入必然同一输出。
"""
from __future__ import annotations
import argparse
import numpy as np
from collections import deque


class StiffnessFeaturizer:
    """在线短窗差分的切线刚度判据特征计算器，随仿真步长调用 step()。"""

    def __init__(self, W: int = 4, eps_x: float = 1e-3, d0: float = 1.0,
                 eta_thr: float = 0.4, rho_thr: float = 2.5,
                 zeta_thr: float = 1.0, F_lim: float = float('inf')):
        self.W = W
        self.eps_x = eps_x
        self.d0 = d0
        self.eta_thr = eta_thr
        self.rho_thr = rho_thr
        self.zeta_thr = zeta_thr
        self.F_lim = F_lim

        self._x = deque(maxlen=W + 1)
        self._F = deque(maxlen=W + 1)
        self._k = deque(maxlen=W + 1)
        self._healthy_k = deque(maxlen=64)   # 健康段（压入有效）的 kappa，作卡阻基线
        self.peak_k = 0.0
        self.prev_k = 0.0
        self.small_dx_run = 0

    def reset(self):
        self._x.clear(); self._F.clear(); self._k.clear(); self._healthy_k.clear()
        self.peak_k = 0.0; self.prev_k = 0.0; self.small_dx_run = 0

    def step(self, F_n: float, F_t: float, x_n: float, u_marker,
             mu_s: float | None = None):
        """返回 (f_stiff, aux)。

        f_stiff = [kappa, eta, rho, zeta, dx_n] ∈ R^5
        aux 含 mask_valid 与各中间量，便于画可解释曲线 / 打标签。
        """
        self._x.append(float(x_n))
        self._F.append(float(F_n))
        if len(self._x) < self.W + 1:
            return np.zeros(5, dtype=np.float64), {'mask_valid': False, 'warmup': True}

        # 3.2 短窗差分
        dx_n = self._x[-1] - self._x[0]
        dF_n = self._F[-1] - self._F[0]
        u = np.asarray(u_marker, dtype=np.float64).reshape(-1)
        u_bar = float(np.mean(u)) if u.size else 0.0

        valid = abs(dx_n) >= self.eps_x
        # 3.3 切线刚度（含卡阻情形的处理）
        if valid:
            kappa = max(0.0, dF_n / dx_n)
            self.prev_k = kappa
            self._healthy_k.append(kappa)
        elif dF_n > 0:
            # 压入停滞而法向力仍在上涨 → 切线刚度趋于极大，这正是"卡阻"的物理征兆。
            # 用 eps_x 作分母下限得到一个大值，使 rho 能突增；若沿用 prev_k 会让
            # 卡阻判据自我失效（rho 永远不涨），这是必须避免的实现陷阱。
            kappa = dF_n / self.eps_x
            self.prev_k = kappa
        else:
            kappa = self.prev_k
        self.peak_k = max(self.peak_k, kappa)
        self._k.append(kappa)

        # 3.4 刚度比与卡阻比
        eta = kappa / self.peak_k if self.peak_k > 0 else 1.0
        kbar = float(np.mean(self._k)) if len(self._k) > 0 else kappa
        rho = kappa / kbar if kbar > 0 else 1.0

        # 3.5 两路滑移证据
        zeta_marker = abs(u_bar) / self.d0
        if mu_s is not None and F_n > 0:
            zeta_force = abs(F_t) / (mu_s * F_n)
        else:
            zeta_force = 0.0            # mu-free：部署期只用 marker 路
        zeta = max(zeta_marker, zeta_force)

        f = np.array([kappa, eta, rho, zeta, dx_n], dtype=np.float64)
        aux = {
            'mask_valid': valid,
            'dF_n': dF_n, 'u_bar': u_bar,
            'zeta_marker': zeta_marker, 'zeta_force': zeta_force,
            'cone_margin': max(0.0, 1.0 - zeta_force) if mu_s is not None else None,
            'peak_k': self.peak_k, 'kbar': kbar,
        }
        return f, aux

    def label_rules(self, f_stiff, aux, F_n, sigma_von_mises=None,
                    slip_priv=None, N_j: int = 4, ds_thr: float = 1.0):
        """第 4 节阈值化标签判定（需特权量；仅离线标注期调用）。

        返回 (y_yield, y_jam, y_slip)。刚体任务 sigma_von_mises=None 时自动用代理规则。
        """
        kappa, eta, rho, zeta, dx_n = f_stiff
        if abs(dx_n) <= self.eps_x:
            self.small_dx_run += 1
        else:
            self.small_dx_run = 0

        if sigma_von_mises is not None:
            y_yield = int(sigma_von_mises >= self._sigma_y) if hasattr(self, '_sigma_y') else 0
        else:  # 刚体代理：力越限 且 eta 跌落 且仍在继续压入
            y_yield = int(F_n >= self.F_lim and eta <= self.eta_thr and dx_n > self.eps_x)
        # 卡阻判定用"相对健康基线的刚度放大倍数"，而不是 rho（窗内均值比）。
        # 原因：rho 的分母是窗内均值，卡阻持续时窗内均值也被拉高、rho 迅速回落到 1，
        # 只在刚进入卡阻的 1~2 帧突增；而"连续 N_j 帧压入停滞"要求持续，两者时间尺度
        # 错位会导致卡阻永远判不出来。改用健康段 kappa 中位数作基线，语义仍是
        # "刚度相对正常接触放大了 rho_thr 倍"，且能持续成立。
        kref = float(np.median(self._healthy_k)) if len(self._healthy_k) else float(kappa)
        stiff_blowup = kappa >= self.rho_thr * max(kref, 1e-9)
        y_jam = int(stiff_blowup and self.small_dx_run >= N_j)
        y_slip = int(zeta >= self.zeta_thr or (slip_priv is not None and slip_priv > ds_thr))
        return (y_yield, y_jam, y_slip)

    def set_yield_strength(self, sigma_y: float):
        """Tier 2 可变形体任务：设置材料屈服强度以启用真屈服判定。"""
        self._sigma_y = float(sigma_y)


def compute_sequence(F_n, F_t, x_n, u_marker, mu_s=None, W=4, with_labels=False,
                     sigma_von_mises=None, slip_priv=None, N_j=4, **kw):
    """离线批量版：把整条轨迹的判据特征一次算完，返回 (T,5) 与 aux 列表。

    with_labels=True 时额外返回 (T,3) 标签。**标签必须与特征在同一个 featurizer
    实例上计算**：卡阻判定依赖内部维护的健康段基线 `_healthy_k` 与连续停滞计数
    `small_dx_run`，另建实例会让基线为空、判定失效。
    """
    feat = StiffnessFeaturizer(W=W, **kw)
    F_n, F_t, x_n = map(lambda a: np.asarray(a, dtype=float).reshape(-1), (F_n, F_t, x_n))
    u = np.asarray(u_marker, dtype=float)
    T = len(x_n)
    out = np.zeros((T, 5), dtype=np.float64)
    auxs, labels = [], []
    sv = np.asarray(sigma_von_mises).reshape(-1) if sigma_von_mises is not None else None
    sp = np.asarray(slip_priv).reshape(-1) if slip_priv is not None else None
    for t in range(T):
        um = u[t] if u.ndim >= 1 and len(u) == T else np.zeros(1)
        out[t], aux = feat.step(F_n[t], F_t[t], x_n[t], um, mu_s)
        auxs.append(aux)
        if with_labels:
            labels.append(feat.label_rules(
                out[t], aux, F_n[t],
                sigma_von_mises=(sv[t] if sv is not None else None),
                slip_priv=(sp[t] if sp is not None else None), N_j=N_j))
    if with_labels:
        return out, auxs, np.asarray(labels, dtype=int)
    return out, auxs


def self_test():
    """用《创新点1.docx》样例两行验证公式自洽（含前 W 帧预热）。"""
    W = 1
    feat = StiffnessFeaturizer(W=W, d0=1.0, eps_x=1e-3)
    # 预热：构造一个健康接触序列，最后两帧对应样例的 312/313 步
    xs = [2.90, 3.02, 3.20, 3.38]
    Fs = [6.0, 7.2, 8.4, 9.1]
    Fts = [1.2, 1.4, 1.8, 2.0]
    us = [0.1, 0.2, 0.3, 0.4]
    print(' t   x_n   dx_n   F_n   dF_n   kappa    eta    rho   zeta   mask')
    f_last, aux_last = None, None
    for i in range(len(xs)):
        f, aux = feat.step(Fs[i], Fts[i], xs[i], [us[i]], mu_s=0.62)
        k, e, r, z, dx = f
        print(f'{i:2d}  {xs[i]:5.2f} {dx:6.2f} {Fs[i]:5.1f} {aux.get("dF_n", 0):6.2f} '
              f'{k:7.2f} {e:6.2f} {r:6.2f} {z:6.2f}   {aux.get("mask_valid", False)}')
        f_last, aux_last = f, aux
    print('\n最后一帧 f_stiff =', np.round(f_last, 3))
    print('zeta_force =', round(aux_last['zeta_force'], 3), '（应 <1，摩擦锥内，y_slip=0）')
    print('判据自洽性：kappa 10.00 -> 6.67 -> 3.89 持续衰减，eta 1.00 -> 0.67 -> 0.39 跌落，')
    print('            zeta=0.40 未超锥，对应"逼近屈服但尚未滑移"，与样例第 313 步定性一致。')
    print('说明：W=1 用相邻帧差分；正式跑用 W=3~5、标定阈值，并让 mu_s 只在标签端使用。')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        self_test()
    else:
        print(__doc__)
