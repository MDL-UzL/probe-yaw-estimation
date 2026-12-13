"""Uncertainty of the anatomical axis (ground truth) from independent axis estimates -> WORK_DIR/paper/

TUS-REC2024 (per arm = subject x side): axes from the straight sweeps (PC1 of the image centres, as in
scripts/tusrec/01_inventory_gt_yaw.py) of the perpendicular (Per) DtP and PtD and the parallel (Par) DtP and PtD sweeps;
reference axis = mean of the two Per axes. Reported: 3D angle between axes and the yaw-relevant difference, i.e. the mean
difference of the yaw of all six Per sweeps of the arm computed with axis A and axis B. Additionally the chord direction of
the curved Per sweeps (C, S) as an indicator of arm stability within the Per protocol.
Forearm (in-house, proximal-to-distal only): axis from the first vs. second half of the straight sweep, and axis of the
straight sweep (reference) vs. motion axis of the real -45/+45 deg sweeps, evaluated on the three real sweeps.
Spearman correlation between per-arm error (TUS-REC2024 CV) and axis discrepancy.
Outputs: gt_uncertainty_tusrec.csv, gt_uncertainty_inhouse.csv, gt_uncertainty_summary.json
"""
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import config  # noqa: E402
from yawest.tusrec import local_frames, scan_files  # noqa: E402
from yawest.yaw import fold90, pca_axis, yaw_deg  # noqa: E402

_spec = importlib.util.spec_from_file_location('build_cache', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                                                           'inhouse_segthy', '01_build_cache.py'))
_bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bc)
OUT = config.PAPER_WORK


def ang3d(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1))))


def mean_axis(u, v):
    v = v if u @ v >= 0 else -v
    return (u + v) / np.linalg.norm(u + v)


def mean_yaw_diff(geoms, fA, fB):
    return float(np.concatenate([fold90(yaw_deg(a, n, fA) - yaw_deg(a, n, fB)) for a, n in geoms]).mean())


def q(x):
    x = np.abs(np.asarray(x, dtype=float))
    return dict(n=int(len(x)), median=round(float(np.median(x)), 2), q1=round(float(np.percentile(x, 25)), 2),
                q3=round(float(np.percentile(x, 75)), 2), max=round(float(x.max()), 2), rms=round(float(np.sqrt((x ** 2).mean())), 2))


def tusrec():
    geo = {}
    for subj, name, _, tpath, _ in scan_files():
        with h5py.File(tpath, 'r') as h:
            centre, a, _, n, _ = local_frames(h['tforms'][:])
        geo[(subj, name)] = (centre, a, n)
    rows = []
    for subj, arm in sorted({(s, nm[:2]) for s, nm in geo}):
        ax = {f'{o}_{d}': pca_axis(geo[(subj, f'{arm}_{o}_L_{d}')][0])[0] for o in ['Per', 'Par'] for d in ['DtP', 'PtD']}
        f_per, f_par = mean_axis(ax['Per_DtP'], ax['Per_PtD']), mean_axis(ax['Par_DtP'], ax['Par_PtD'])
        per = [geo[(subj, f'{arm}_Per_{f}_{d}')][1:] for f in 'LCS' for d in ['DtP', 'PtD']]
        chords = [geo[(subj, f'{arm}_Per_{f}_{d}')][0] for f in 'CS' for d in ['DtP', 'PtD']]
        f_cs = None
        for c in chords:
            v = (c[-1] - c[0]) / np.linalg.norm(c[-1] - c[0])
            f_cs = v if f_cs is None else mean_axis(f_cs, v)
        rows.append(dict(subject=subj, arm=arm, holdout=subj in ('050', '051', '052'),
                         ang3d_dtp_ptd=ang3d(ax['Per_DtP'], ax['Per_PtD']), dyaw_dtp_ptd=mean_yaw_diff(per, ax['Per_DtP'], ax['Per_PtD']),
                         ang3d_per_par=ang3d(f_per, f_par), dyaw_per_par=mean_yaw_diff(per, f_per, f_par),
                         ang3d_per_curvedchord=ang3d(f_per, f_cs), dyaw_per_curvedchord=mean_yaw_diff(per, f_per, f_cs)))
    return pd.DataFrame(rows)


def inhouse():
    c = _bc.CFG['arm']
    meta = json.load(open(f'{config.OLD_WORK}/cache/arm/meta.json'))
    rows = []
    for k in range(meta['n_sweeps']):
        g = {gr: _bc.frames_axes(np.load(f'{config.OLD_WORK}/cache/arm/Ts_{gr}_{k:02d}.npy'), c['H'], c['W'], c['spacing'])
             for gr in (1, 3, 5)}
        f0 = pca_axis(g[3][2])[0]
        h1, h2 = pca_axis(g[3][2][:100])[0], pca_axis(g[3][2][100:])[0]
        real = [(g[gr][0], g[gr][1]) for gr in (1, 3, 5)]
        r = dict(subject=k, ang3d_halves=ang3d(h1, h2), dyaw_halves=mean_yaw_diff(real, h1, h2))
        for gr, lab in [(1, 'm45'), (5, 'p45')]:
            fg = pca_axis(g[gr][2])[0]
            r.update({f'ang3d_straight_{lab}': ang3d(f0, fg), f'dyaw_straight_{lab}': mean_yaw_diff(real, f0, fg)})
        rows.append(r)
    return pd.DataFrame(rows)


def per_arm_error(run):
    df = pd.concat([pd.read_csv(f'{config.TUS_WORK}/runs/{run}_f{f}/pred_real.csv', dtype={'subject': str}) for f in range(5)],
                   ignore_index=True)
    df['arm'] = df.scan.str[:2]
    df['err'] = np.abs(fold90(df.pred - df['gt']))
    return df.groupby(['subject', 'arm']).err.mean().rename(f'mae_{run}')


def main():
    t, h = tusrec(), inhouse()
    for run in ['heat_causal', 'heat_causal_real50']:
        t = t.join(per_arm_error(run), on=['subject', 'arm'])
    t.to_csv(f'{OUT}/gt_uncertainty_tusrec.csv', index=False)
    h.to_csv(f'{OUT}/gt_uncertainty_inhouse.csv', index=False)
    s = {f'tusrec_{c}': q(t[c]) for c in t.columns if c.startswith(('ang3d', 'dyaw'))}
    s['tusrec_dyaw_per_par_signed_mean_by_side'] = {k: round(float(v), 2) for k, v in t.groupby('arm').dyaw_per_par.mean().items()}
    s['tusrec_sd_estimate_reference_axis'] = round(float(np.sqrt((t.dyaw_dtp_ptd ** 2).mean()) / 2), 2)
    s.update({f'inhouse_{c}': q(h[c]) for c in h.columns if c.startswith(('ang3d', 'dyaw'))})
    s['inhouse_dyaw_straight_pm45_pooled'] = q(np.r_[h.dyaw_straight_m45, h.dyaw_straight_p45])
    cv = t[~t.holdout]
    for run in ['heat_causal', 'heat_causal_real50']:
        for col in ['dyaw_dtp_ptd', 'dyaw_per_par']:
            r, p = spearmanr(cv[f'mae_{run}'], cv[col].abs())
            s[f'spearman_{run}_vs_abs_{col}'] = dict(rho=round(float(r), 3), p=round(float(p), 4), n=int(len(cv)))
    json.dump(s, open(f'{OUT}/gt_uncertainty_summary.json', 'w'), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
