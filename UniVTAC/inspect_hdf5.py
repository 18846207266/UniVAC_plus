# -*- coding: utf-8 -*-
"""核对官方 HDF5 的逐字段结构：路径、形状、dtype、数值范围。

用法（VSCode 远程终端，conda activate UniVTAC 后）：
    python inspect_hdf5.py /path/to/xxx.hdf5
    python inspect_hdf5.py /path/to/hdf5_dir          # 只打印目录下第一个文件
    python inspect_hdf5.py xxx.hdf5 --full           # 额外打印每个 datasets 的首帧统计

零 GPU、零副作用，只读。
"""
import argparse
import os
import sys
import h5py
import numpy as np


def short(x, n=8):
    a = np.asarray(x).ravel()
    head = np.array2string(a[:n], precision=4, separator=', ', max_line_width=120)
    return f"min={np.nanmin(a):.4g} max={np.nanmax(a):.4g} mean={np.nanmean(a):.4g} head=[{head}]"


def walk(name, obj, full=False):
    if isinstance(obj, h5py.Dataset):
        shp, dt = obj.shape, obj.dtype
        line = f"  D  /{name:<45} shape={str(shp):<22} dtype={str(dt):<10}"
        if full and np.issubdtype(dt, np.number):
            try:
                line += "  " + short(obj[()])
            except Exception as e:
                line += f"  <read failed: {e}>"
        print(line)
    else:
        print(f"  G  /{name}/   attrs={dict(obj.attrs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--full', action='store_true')
    a = ap.parse_args()

    p = a.path
    if os.path.isdir(p):
        fs = sorted(f for f in os.listdir(p) if f.endswith(('.hdf5', '.h5')))
        if not fs:
            print('目录里没有 hdf5 文件:', p)
            sys.exit(1)
        p = os.path.join(p, fs[0])
        print(f'目录模式：共 {len(fs)} 个文件，展示第一个 {os.path.basename(p)}')

    print('=' * 100)
    print('FILE:', p, ' size =', round(os.path.getsize(p) / 1024**2, 2), 'MB')
    print('=' * 100)
    with h5py.File(p, 'r') as f:
        print('root attrs:', dict(f.attrs))
        print('root keys :', list(f.keys()))
        print('-' * 100)
        f.visititems(lambda n, o: walk(n, o, a.full))
    print('-' * 100)

    # 明确回答方案里最关心的三个问题
    print('\n=== 关键字段核查 ===')
    with h5py.File(p, 'r') as f:
        keys = set()
        f.visit(lambda n: keys.add('/' + n))
        for want in ['/observations/qpos', '/observations/qvel', '/action']:
            print(f'  {want:<32} {"OK" if want in keys else "MISSING"}')
        imgs = sorted(k for k in keys if '/images/' in k)
        print(f'  图像/触觉 datasets ({len(imgs)}):')
        for k in imgs:
            print('    ', k)
        force_like = sorted(k for k in keys if any(
            w in k.lower() for w in ('force', 'contact', 'penetrat', 'slip', 'stress', 'material', 'label')))
        print(f'  疑似力/特权/标签字段 ({len(force_like)}):', force_like if force_like else '无 —— 符合预期：官方不落盘特权状态')
    print('\n把上面这份输出贴给我，我据此定 stiffness_features.py 的字段适配层。')


if __name__ == '__main__':
    main()
