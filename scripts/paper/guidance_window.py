"""Smoothing of the per-frame predictions for guidance: cumulative mean vs. causal sliding windows -> WORK_DIR/paper/

Heatmap regression, causal 20-frame window, all test sweeps of the five folds (forearm, SegThy, TUS-REC2024 CV).
Variants per sweep: cumulative mean of all predictions so far, mean of the last 15 / 30 predictions, raw per-frame prediction.
MAE per fold, then mean +- SD over folds (as Table 1).
Synthetic step test: predictions of two test sweeps of the same subject are concatenated (sweep A, then sweep B); reported
is the number of frames after the switch until |estimate - GT_B| < 5 deg holds for at least 10 consecutive frames.
  forearm: real -45/+45 deg sweep -> straight sweep; SegThy: +-45 deg group -> 0 deg group;
  TUS-REC2024: per arm, the Per sweep with the most negative mean yaw -> the one with the smallest |mean yaw|.
  The transition inside the 20-frame network input (mixed frames) is not modelled.
Outputs: guidance_window.csv, guidance_step.csv, guidance_step_pairs.csv
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from yawest.yaw import fold90  # noqa: E402

OUT = config.PAPER_WORK
TOL, HOLD = 5.0, 10
VARIANTS = ['cum', 'last15', 'last30', 'raw']


def smooth(p, how):
    s = pd.Series(np.asarray(p, dtype=float))
    if how == 'cum':
        return s.expanding().mean().to_numpy()
    if how == 'raw':
        return s.to_numpy()
    return s.rolling(int(how[4:]), min_periods=1).mean().to_numpy()


def load(ds, run):
    out = []
    for f in range(5):
        if ds in ('arm', 'segthy'):
            df = pd.read_csv(f'{config.OLD_WORK}/runs/{run}_f{f}/pred_test.csv')
            df['key'] = df.sweep.astype(str) + '_' + df.group.astype(str)
        else:
            df = pd.read_csv(f'{config.TUS_WORK}/runs/{run}_f{f}/pred_real.csv', dtype={'subject': str})
            df['key'] = df.subject + '_' + df.scan
        df['fold'] = f
        out.append(df.sort_values(['key', 'frame']))
    return pd.concat(out, ignore_index=True)


def window_table():
    rows = []
    for col, ds, run, sel in [('arm_all', 'arm', 'arm_heat_causal', None), ('arm_real45', 'arm', 'arm_heat_causal', [1, 5]),
                              ('segthy', 'segthy', 'segthy_heat_causal', None), ('tus_cv_sim', 'tus', 'heat_causal', None),
                              ('tus_cv_real50', 'tus', 'heat_causal_real50', None)]:
        df = load(ds, run)
        if sel:
            df = df[df.group.isin(sel)].copy()
        first = df.groupby('key').frame.transform('min')
        for v in VARIANTS:
            df[v] = df.groupby('key', sort=False).pred.transform(lambda p: smooth(p, v))
            e = np.abs(fold90(df[v] - df['gt']))
            fm = e.groupby(df.fold).mean()
            rows.append(dict(column=col, variant=v, mae_mean=fm.mean(), mae_sd=fm.std(ddof=1),
                             mae_first40=e[(df.frame - first) < 40].groupby(df.fold).mean().mean(),
                             mae_after40=e[(df.frame - first) >= 40].groupby(df.fold).mean().mean(), n_sweeps=df.key.nunique()))
    return pd.DataFrame(rows)


def settle(s, gt, start):
    ok = np.abs(fold90(s[start:] - gt[start:])) < TOL
    for i in range(len(ok) - HOLD + 1):
        if ok[i:i + HOLD].all():
            return i
    return np.nan


def step_pairs():
    pairs = []
    for ds, run in [('arm', 'arm_heat_causal'), ('segthy', 'segthy_heat_causal')]:
        for sw, d in load(ds, run).groupby('sweep'):
            g = {gr: x.sort_values('frame') for gr, x in d.groupby('group')}
            pairs += [(ds, f'{sw}', g[a], g[3]) for a in (1, 5)]
    for run in ['heat_causal', 'heat_causal_real50']:
        df = load('tus', run)
        df = df[df.scan.str.contains('_Per_')].copy()
        df['arm'] = df.scan.str[:2]
        for (subj, arm), d in df.groupby(['subject', 'arm']):
            m = d.groupby('scan')['gt'].mean()
            a, b = m.idxmin(), m.abs().idxmin()
            if a != b:
                pairs.append((f'tus_{run}', f'{subj}_{arm}', d[d.scan == a].sort_values('frame'), d[d.scan == b].sort_values('frame')))
    rows = []
    for ds, key, A, Bs in pairs:
        p, gt = np.r_[A.pred.to_numpy(), Bs.pred.to_numpy()], np.r_[A['gt'].to_numpy(), Bs['gt'].to_numpy()]
        r = dict(dataset=ds, pair=key, step_deg=float(Bs['gt'].mean() - A['gt'].mean()), n_after=len(Bs))
        r.update({f'settle_{v}': settle(smooth(p, v), gt, len(A)) for v in VARIANTS[:3]})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    w = window_table()
    w.round(2).to_csv(f'{OUT}/guidance_window.csv', index=False)
    s = step_pairs()
    s.to_csv(f'{OUT}/guidance_step_pairs.csv', index=False)
    agg = []
    for ds, d in s.groupby('dataset'):
        r = dict(dataset=ds, n_pairs=len(d), step_abs_median=d.step_deg.abs().median())
        for v in VARIANTS[:3]:
            x = d[f'settle_{v}']
            r.update({f'{v}_median_frames': x.median(), f'{v}_q1': x.quantile(0.25), f'{v}_q3': x.quantile(0.75),
                      f'{v}_never_frac': x.isna().mean()})
        agg.append(r)
    pd.DataFrame(agg).round(2).to_csv(f'{OUT}/guidance_step.csv', index=False)
    print(w.round(2).to_string())
    print(pd.DataFrame(agg).round(2).to_string())


if __name__ == '__main__':
    main()
