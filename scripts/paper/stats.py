"""Per-subject yaw errors, bootstrap confidence intervals and paired tests for Table 1 -> WORK_DIR/paper/

MAE per subject: mean absolute error over all frames of the subject (each subject is a test subject in exactly one fold;
forearm: sweep k = subject k, SegThy: sweep k = subject k // 2). Constant baseline: mean training yaw of the fold.
Hold-out (TUS-REC2024, 3 subjects): mean over the five fold models, descriptive only.
CI: 95 % percentile bootstrap over subjects (10 000 resamples, seed 0).
Tests: paired two-sided Wilcoxon signed-rank test over subjects, Holm correction over all tests.
Outputs: per_subject_mae.csv, stats_ci.csv, stats.csv, stats_check_tab1.csv (fold mean +- SD, as in Table 1)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import config  # noqa: E402
from yawest.metrics import err  # noqa: E402

OUT = config.PAPER_WORK
RUNS = {'arm': dict(heat='arm_heat_causal', cls='arm_cls_causal', direct='arm_direct_causal_flat'),
        'segthy': dict(heat='segthy_heat_causal', cls='segthy_cls_causal', direct='segthy_direct_causal_flat'),
        'tus': dict(heat='heat_causal', cls='cls_causal', direct='direct_causal_flat', real50='heat_causal_real50',
                    real100='heat_causal_real100')}


def old_per_subject(ds, method, run, pm45=False):
    meta = json.load(open(f'{config.OLD_WORK}/cache/{ds}/meta.json'))
    yaw = np.load(f'{config.OLD_WORK}/cache/{ds}/yaw.npz')
    out = []
    for f in range(5):
        rd = f'{config.OLD_WORK}/runs/{run}_f{f}'
        cfg = json.load(open(f'{rd}/config.json'))
        df = pd.read_csv(f'{rd}/pred_test.csv')
        if pm45:
            df = df[df.group.isin([1, 5])].copy()
        tr = [k for k, s in enumerate(meta['subject_of_sweep']) if s in cfg['train_subjects']]
        const = float(np.mean([yaw[f"{cfg.get('label', 'rel')}_{g}_{k:02d}"].mean() for g in range(7) for k in tr]))
        df['subject'] = [meta['subject_of_sweep'][k] for k in df.sweep]
        df['fold'] = f
        df[method], df['const'], df['zero'] = err(df.pred, df['gt']), err(const, df['gt']), err(0, df['gt'])
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    return df.groupby('subject')[[method, 'const', 'zero']].mean(), df.groupby('fold')[[method, 'const', 'zero']].mean()


def tus_per_subject(method, run, part='real'):
    gt_all = np.load(f'{config.TUS_WORK}/cache/gt_yaw.npz')
    out = []
    for f in range(5):
        rd = f'{config.TUS_WORK}/runs/{run}_f{f}'
        cfg = json.load(open(f'{rd}/config.json'))
        const = float(np.mean(np.concatenate([gt_all[f'{s}/{a}_Per_{fm}_{d}'] for s in cfg['train'] for a in ['LH', 'RH']
                                              for fm in 'LCS' for d in ['DtP', 'PtD']])))
        df = pd.read_csv(f'{rd}/pred_{part}.csv', dtype={'subject': str})
        df['fold'] = f
        df[method], df['const'], df['zero'] = err(df.pred, df['gt']), err(const, df['gt']), err(0, df['gt'])
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    return df.groupby('subject')[[method, 'const', 'zero']].mean(), df.groupby('fold')[[method, 'const', 'zero']].mean()


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    cols, check = {}, []
    jobs = [('arm_all', lambda m, r: old_per_subject('arm', m, r), 'arm'),
            ('arm_real45', lambda m, r: old_per_subject('arm', m, r, pm45=True), 'arm'),
            ('segthy', lambda m, r: old_per_subject('segthy', m, r), 'segthy'),
            ('tus_cv', lambda m, r: tus_per_subject(m, r, 'real'), 'tus'),
            ('tus_holdout', lambda m, r: tus_per_subject(m, r, 'holdout'), 'tus')]
    for col, fn, ds in jobs:
        frames = []
        for method, run in RUNS[ds].items():
            s, fm = fn(method, run)
            frames.append(s[[method]])
            check.append(dict(column=col, method=method, fold_mean=fm[method].mean(), fold_sd=fm[method].std(ddof=1)))
        frames.append(s[['const', 'zero']])
        check += [dict(column=col, method=b, fold_mean=fm[b].mean(), fold_sd=fm[b].std(ddof=1)) for b in ['const', 'zero']]
        cols[col] = pd.concat(frames, axis=1)
    pd.DataFrame(check).round(2).to_csv(f'{OUT}/stats_check_tab1.csv', index=False)
    pd.concat(cols, names=['column', 'subject']).reset_index().round(3).to_csv(f'{OUT}/per_subject_mae.csv', index=False)
    ci = []
    for col, d in cols.items():
        for m in d.columns:
            mean, lo, hi = boot_ci(d[m])
            ci.append(dict(column=col, method=m, n_subjects=len(d), mean=mean, ci_lo=lo, ci_hi=hi, median=float(d[m].median()),
                           sd=float(d[m].std(ddof=1))))
    pd.DataFrame(ci).round(2).to_csv(f'{OUT}/stats_ci.csv', index=False)
    tests = [(c, 'heat', o) for c in ['arm_all', 'arm_real45', 'segthy', 'tus_cv'] for o in ['cls', 'direct', 'const']]
    tests += [('tus_cv', 'real50', 'heat'), ('tus_cv', 'real50', 'const')]
    rows = []
    for col, a, b in tests:
        d = cols[col]
        res = wilcoxon(d[a], d[b], alternative='two-sided')
        rows.append(dict(column=col, a=a, b=b, n=len(d), mae_a=d[a].mean(), mae_b=d[b].mean(), median_diff=float((d[a] - d[b]).median()),
                         n_a_better=int((d[a] < d[b]).sum()), W=float(res.statistic), p=float(res.pvalue)))
    st = pd.DataFrame(rows)
    st['p_holm'] = holm(st.p)
    st.to_csv(f'{OUT}/stats.csv', index=False, float_format='%.4g')
    print(pd.DataFrame(ci).round(2).to_string())
    print(st.to_string())


if __name__ == '__main__':
    main()
