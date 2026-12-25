# -*- coding: utf-8 -*-
"""把官方 ALOHA 风格 HDF5 适配成 stiffness_features.compute_sequence() 的输入。

设计原则：**宽容探测、诚实报缺**。官方字段名还没核对过，所以每个字段都给一组候选
路径；找不到的字段一律置 None 并在报告里明确列出，绝不假装有、绝不伪造数值。

用法：
    python hdf5_adapter.py <episode.hdf5>                 # 打印适配报告（只读）
    python hdf5_adapter.py <episode.hdf5> --full           # 附首帧数值
    python hdf5_adapter.py <hdf5_dir>                    # 目录模式，取第一个文件
    python hdf5_adapter.py <episode.hdf5> --json out.json # 导出字段映射到 JSON

作为库：
    from hdf5_adapter import load_episode
    ep = load_episode(path)
    ep['F_n'], ep['F_t'], ep['x_n'], ep['u_marker'] ...   # 可能为 None

零 GPU、零副作用，只读。需要 h5py + numpy。
"""
from __future__ import annotations
import argparse
import json
import os
import numpy as np
import h5py

# ---------------------------------------------------------------- 候选路径表
# 官方 ALOHA 约定 + 本方案 Tier 1 新增的 privileged 字段，均按候选顺序探测
CANDIDATES = {
    'qpos': ['/observations/qpos', '/qpos'],
    'qvel': ['/observations/qvel', '/qvel'],
    'action': ['/action', '/observations/action'],
    'F_n': ['/priv/contact_force_n', '/priv/force_n', '/priv/contact_force'],
    'F_t': ['/priv/contact_force_t', '/priv/force_t'],
    'penetration': ['/priv/penetration', '/priv/indentation'],
    'slip': ['/priv/slip', '/priv/relative_slip'],
    'stress_von_mises': ['/priv/stress_von_mises', '/priv/stress', '/priv/sigma_vm'],
    'stiffness': ['/stiffness', '/priv/stiffness'],
    'label': ['/label', '/labels', '/priv/label'],
}
IMAGE_GROUP_CANDIDATES = ['/observations/images', '/images', '/observations/image']
TACTILE_HINTS = ('tactile', 'gel', 'marker', 'height', 'depth', 'camera', 'rgb', 'wrist', 'high')


# ---------------------------------------------------------------- fk_hook 协议
# x_n 需要"qpos → 末端位姿 → 沿接触法向投影"，这一步依赖机器人 URDF/链参数与
# Isaac 侧的接触法向，本机没有，绝不伪造。服务器侧按下面的协议注册一个实现即可。
FK_HOOK = None


def register_fk_hook(fn):
    """注册服务器侧的正运动学 + 法向投影实现。

    协议（fn 的签名与返回值）：
        fn(qpos: np.ndarray (T, n_joint)) -> np.ndarray (T,)
        语义：对每一帧，
          1) p_t = FK(qpos_t)                     # 末端位置，Isaac/URDF 提供
          2) n̂_t = 接触法向单位向量               # 由接触点集合的法向均值给出
          3) x_n(t) = (p_t − p_ref) · n̂_t         # p_ref 取首次接触时的末端位置
        单位：mm（与 κ=ΔF_n/Δx_n 的 N/mm 保持一致）

    服务器侧示例（放在 UniVTAC 仓库内，能 import Isaac 相关模块）：
        from hdf5_adapter import register_fk_hook
        def fk_xn(qpos):
            ...  # 用 envs 里的 robot FK 与接触法向
            return x_n
        register_fk_hook(fk_xn)

    注册后 load_episode() 在没有 privileged penetration 时会自动调用它补出 x_n。
    """
    global FK_HOOK
    FK_HOOK = fn
    return fn


def _flat_paths(f):
    paths = []
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            paths.append('/' + name)
    f.visititems(visit)
    return paths


def _resolve(f, cands, paths):
    for c in cands:
        if c in f:
            return c
    # 退化匹配：按末段名字找（官方有时把 images 放在 root 下）
    for c in cands:
        tail = c.rsplit('/', 1)[-1]
        for p in paths:
            if p.rsplit('/', 1)[-1] == tail:
                return p
    return None


def load_episode(path: str) -> dict:
    """只读打开一个 episode，返回字段映射与探测报告。"""
    if os.path.isdir(path):
        fs = sorted(x for x in os.listdir(path) if x.endswith(('.hdf5', '.h5')))
        if not fs:
            raise FileNotFoundError('目录里没有 hdf5：' + path)
        path = os.path.join(path, fs[0])

    out = {'file': path, 'resolved': {}, 'missing': [], 'images': {},
           'attrs': {}, 'shapes': {}, 'notes': []}
    with h5py.File(path, 'r') as f:
        paths = _flat_paths(f)
        out['all_paths'] = paths
        out['attrs'] = {k: str(v) for k, v in f.attrs.items()}
        for key, cands in CANDIDATES.items():
            p = _resolve(f, cands, paths)
            if p is None:
                out['missing'].append(key)
                continue
            d = f[p]
            out['resolved'][key] = p
            out['shapes'][key] = {'shape': list(d.shape), 'dtype': str(d.dtype)}
            try:
                out[key] = d[()]
            except Exception as e:
                out['notes'].append(f'{key} 读取失败: {e}')
                out[key] = None

        # 图像/触觉组：列出所有含触觉关键词的 dataset
        for g in IMAGE_GROUP_CANDIDATES:
            if g in f:
                for k in f[g]:
                    if isinstance(f[g][k], h5py.Dataset):
                        out['images'][g.rstrip('/') + '/' + k] = list(f[g][k].shape)
        if not out['images']:
            for p in paths:
                if any(h in p.lower() for h in TACTILE_HINTS):
                    out['images'][p] = list(f[p].shape)

    # ---- 派生：u_marker、x_n、mu_s、y、meta（能派生才派生，否则明确 None）
    for key in ['u_marker', 'x_n', 'mu_s', 'y_yield', 'y_jam', 'y_slip', 'result']:
        out.setdefault(key, None)

    mm = next((p for p in out['images'] if 'marker_motion' in p or 'marker_flow' in p), None)
    if mm:
        with h5py.File(path, 'r') as f:
            arr = f[mm][()]
        # (T,H,W,2) 位移场 → 每帧均值漂移向量；若已是 (T,2) 则直接用
        if arr.ndim == 4 and arr.shape[-1] == 2:
            out['u_marker'] = arr.reshape(arr.shape[0], -1, 2).mean(axis=1)
        elif arr.ndim == 2 and arr.shape[-1] == 2:
            out['u_marker'] = arr
        out['notes'].append(f'u_marker 由 {mm} 的位移场均值得到')
    else:
        out['notes'].append('未找到 marker_motion → u_marker=None（ζ 只剩力比路，需 μ）')

    if out.get('penetration') is not None:
        out['x_n'] = np.asarray(out['penetration'], dtype=float).reshape(-1)
        out['notes'].append('x_n 采用 privileged penetration（真值）')
    elif FK_HOOK is not None and out.get('qpos') is not None:
        try:
            out['x_n'] = np.asarray(FK_HOOK(out['qpos']), dtype=float).reshape(-1)
            out['notes'].append('x_n 由注册的 fk_hook 从 qpos 算出（服务器侧 FK）')
        except Exception as e:
            out['notes'].append(f'fk_hook 调用失败：{e}；x_n=None')
    else:
        out['notes'].append('x_n=None：需由 qpos 经机器人正运动学解末端位姿后沿接触法向投影；'
                            '本机无 URDF/链参数，不能伪造此列。服务器侧用 register_fk_hook() 注册实现')

    # episode 级材料参数 / 成败
    for k in ('mu_s', 'mu', 'E_star', 'n', 'sigma_y', 'result', 'seed', 'task_config'):
        v = out['attrs'].get(k)
        if v is not None:
            out[k if k != 'mu' else 'mu_s'] = v
    if out.get('label') is not None:
        lab = np.asarray(out['label'])
        if lab.ndim == 2 and lab.shape[-1] >= 3:
            out['y_yield'], out['y_jam'], out['y_slip'] = [lab[:, i] for i in range(3)]

    return out


def report(ep, full=False):
    print('=' * 100)
    print('FILE :', ep['file'])
    print('ATTRS:', ep['attrs'] or '{}')
    print('=' * 100)
    print('已解析字段：')
    for k, p in ep['resolved'].items():
        s = ep['shapes'][k]
        line = f'  {k:<18} {p:<42} shape={str(s["shape"]):<20} {s["dtype"]}'
        if full and ep.get(k) is not None:
            a = np.asarray(ep[k]).ravel()
            if np.issubdtype(a.dtype, np.number):
                line += f'  min={np.nanmin(a):.4g} max={np.nanmax(a):.4g}'
        print(line)
    print('\n图像 / 触觉 datasets：')
    for p, sh in ep['images'].items():
        print(f'  {p:<50} {sh}')
    print('\n缺失字段（Tier 0 官方数据预期会缺这些）：')
    print('  ', ep['missing'] or '无')
    print('\n派生结果与限制：')
    for k in ('u_marker', 'x_n', 'mu_s', 'y_yield', 'y_jam', 'y_slip', 'result'):
        v = ep.get(k)
        if v is None:
            print(f'  {k:<12} None')
        elif isinstance(v, np.ndarray):
            print(f'  {k:<12} ndarray {v.shape}')
        else:
            print(f'  {k:<12} {v}')
    for n in ep['notes']:
        print('  NOTE:', n)
    print('\n>>> 可直接喂给 stiffness_features.compute_sequence() 的四列：')
    for k in ('F_n', 'F_t', 'x_n', 'u_marker'):
        v = ep.get(k)
        print(f'  {k:<10} {"OK " + str(np.shape(v)) if v is not None else "MISSING"}')
    ok = all(ep.get(k) is not None for k in ('F_n', 'F_t', 'x_n', 'u_marker'))
    print('\n结论：', '四列齐全，可完整计算 f^stiff' if ok else
          '四列不齐 → 属于 Tier 0，只能算 μ-free 的 ζ^marker；完整 κ/η/ρ 需先做 Tier 1 落盘')
    print('把这份报告贴给我，我据此定最终适配（含 fk_hook 的服务器侧 FK 实现）。')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    ep = load_episode(a.path)
    report(ep, a.full)
    if a.json:
        dump = {k: v for k, v in ep.items() if k not in ('u_marker', 'x_n', 'penetration')
                and not isinstance(v, np.ndarray)}
        dump['derived_shapes'] = {k: list(np.shape(v)) for k, v in ep.items()
                                 if isinstance(v, np.ndarray)}
        with open(a.json, 'w', encoding='utf-8') as fh:
            json.dump(dump, fh, ensure_ascii=False, indent=2)
        print('JSON:', a.json)


if __name__ == '__main__':
    main()
