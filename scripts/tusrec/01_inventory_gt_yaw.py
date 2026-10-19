"""TUS-REC2024: scan inventory, anatomical axis per arm and ground-truth yaw per frame (poses only).

Anatomical axis f per (subject, arm): first principal axis of the probe positions of the two straight perpendicular
sweeps (Per_L, DtP and PtD, averaged). Ground-truth yaw: see yawest/yaw.py.
Outputs (WORK_DIR/tusrec): results/inventory.csv, results/axis_qc.csv, results/gt_yaw_summary.csv, cache/gt_yaw.npz
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import h5py  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from yawest.tusrec import local_frames, scan_files  # noqa: E402
from yawest.yaw import pca_axis, selftest, yaw_deg  # noqa: E402

OUT = config.TUS_WORK
NAME_RE = re.compile(r'^(?P<arm>[A-Z]+)_(?P<orient>[A-Za-z]+)_(?P<form>[A-Za-z]+)_(?P<dir>[A-Za-z]+)$')


def write(path, rows):
    with open(path, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    inv, geo = [], {}
    for subj, name, fpath, tpath, split in scan_files():
        parts = NAME_RE.match(name).groupdict()
        with h5py.File(fpath, 'r') as h:
            nframes = h['frames'].shape[0]
        with h5py.File(tpath, 'r') as h:
            tf = h['tforms'][:]
        centre, a, l, n, _ = local_frames(tf)
        motion, straight = pca_axis(centre)
        geo[(subj, name)] = (centre, a, l, n)
        inv.append(dict(subject=subj, split=split, scan=name, **parts, frames=nframes,
                        path_mm=round(np.linalg.norm(np.diff(centre, axis=0), axis=1).sum(), 1),
                        chord_mm=round(np.linalg.norm(centre[-1] - centre[0]), 1), pc1_var_ratio=round(straight, 4),
                        angle_normal_vs_motion_deg=round(float(np.degrees(np.arccos(np.clip(np.abs(n @ motion), 0, 1))).mean()), 1)))
    write(f'{OUT}/results/inventory.csv', inv)

    axes, qc = {}, []
    for (subj, arm) in sorted({(r['subject'], r['arm']) for r in inv}):
        dirs = [pca_axis(geo[(subj, f'{arm}_Per_L_{d}')][0])[0] for d in ['DtP', 'PtD']]
        dev = np.degrees(np.arccos(np.clip(abs(dirs[0] @ dirs[1]), 0, 1)))
        v2 = dirs[1] if dirs[0] @ dirs[1] >= 0 else -dirs[1]
        axes[(subj, arm)] = (dirs[0] + v2) / np.linalg.norm(dirs[0] + v2)
        qc.append(dict(subject=subj, arm=arm, axis_dev_DtP_vs_PtD_deg=round(float(dev), 2)))
    write(f'{OUT}/results/axis_qc.csv', qc)

    yaws, summ, tests = {}, [], []
    for r in inv:
        centre, a, l, n = geo[(r['subject'], r['scan'])]
        f = axes[(r['subject'], r['arm'])]
        y = yaw_deg(a, n, f)
        yaws[f"{r['subject']}/{r['scan']}"] = y.astype(np.float32)
        tests.append(selftest(a, l, n, f))
        summ.append(dict(subject=r['subject'], split=r['split'], scan=r['scan'], arm=r['arm'], orient=r['orient'],
                         form=r['form'], dir=r['dir'], frames=len(y), yaw_mean=round(float(y.mean()), 2),
                         yaw_sd=round(float(y.std()), 2), yaw_range=round(float(np.ptp(y)), 2)))
    np.savez_compressed(f'{OUT}/cache/gt_yaw.npz', **yaws)
    write(f'{OUT}/results/gt_yaw_summary.csv', summ)
    t = np.array(tests)
    print(f'{len(inv)} scans, {len(axes)} arms; self-test (+30 deg): mean {t[:, 0].mean():.4f}, max SD {t[:, 1].max():.4f}')


if __name__ == '__main__':
    main()
