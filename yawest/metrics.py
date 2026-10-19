"""Per-run metrics. Error per frame = |fold90(pred - gt)|; runs (= folds) are averaged later (mean +- SD over folds).

Baselines per fold: 'uncorrected' (prediction 0) and 'const' (mean ground-truth yaw of the training sweeps).
Causal running estimate ('cum'): mean of all predictions of a sweep up to the current frame.
"""
import json

import numpy as np
import pandas as pd

import config
from .yaw import fold90

GROUPS = [-67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5]


def err(pred, gt):
    return np.abs(fold90(np.asarray(pred) - np.asarray(gt)))


def tusrec_run_metrics(rd):
    cfg = json.load(open(f'{rd}/config.json'))
    gt_all = np.load(f'{config.TUS_WORK}/cache/gt_yaw.npz')
    const = float(np.mean(np.concatenate([gt_all[f'{s}/{a}_Per_{f}_{d}'] for s in cfg['train'] for a in ['LH', 'RH']
                                          for f in 'LCS' for d in ['DtP', 'PtD']])))
    m = dict(method=cfg['method'], window=cfg['window'], head=cfg.get('head', 'pool'), lr=cfg['lr'], fold=cfg['fold'],
             train=f"real{int(round(100 * cfg.get('real_frac', 0)))}{'_aug' if cfg.get('aug') else ''}",
             best_val=cfg.get('best_val_real_mae'))
    for part in ['real', 'holdout']:
        df = pd.read_csv(f'{rd}/pred_{part}.csv', dtype={'subject': str}).sort_values(['subject', 'scan', 'frame'])
        e = err(df.pred, df['gt'])
        cum = df.groupby(['subject', 'scan']).pred.transform(lambda v: v.expanding().mean())
        m.update({f'{part}_mae': e.mean(), f'{part}_median': np.median(e), f'{part}_mae_cum': err(cum, df['gt']).mean(),
                  f'{part}_uncorrected': err(0, df['gt']).mean(), f'{part}_const': err(const, df['gt']).mean()})
        if part == 'real':
            sw = df.groupby(['subject', 'scan']).agg(gt=('gt', 'median'), pred=('pred', 'median'))
            m.update(real_sweep_mae=err(sw.pred, sw['gt']).mean(), real_sweep_corr=np.corrcoef(sw.pred, sw['gt'])[0, 1],
                     real_sweep_const=err(const, sw['gt']).mean())
    sim = pd.read_csv(f'{rd}/pred_sim.csv', dtype={'subject': str})
    sim = sim[sim.coverage >= 0.97]
    m.update(sim_mae=err(sim.pred, sim['gt']).mean(), sim_uncorrected=err(0, sim['gt']).mean())
    m['ms_per_window'] = json.load(open(f'{rd}/runtime.json'))['ms_per_window']
    return m


def old_run_metrics(rd):
    """In-house forearm and SegThy runs; for the forearm also the real +-45 deg groups only."""
    cfg = json.load(open(f'{rd}/config.json'))
    ds = cfg['ds']
    meta = json.load(open(f'{config.OLD_WORK}/cache/{ds}/meta.json'))
    yaw = np.load(f'{config.OLD_WORK}/cache/{ds}/yaw.npz')
    tr = [k for k, s in enumerate(meta['subject_of_sweep']) if s in cfg['train_subjects']]
    const = float(np.mean([yaw[f"{cfg.get('label', 'rel')}_{g}_{k:02d}"].mean() for g in range(7) for k in tr]))
    df = pd.read_csv(f'{rd}/pred_test.csv').sort_values(['sweep', 'group', 'frame'])
    df['cum'] = df.groupby(['sweep', 'group']).pred.transform(lambda v: v.expanding().mean())
    e, ec = err(df.pred, df['gt']), err(df.cum, df['gt'])
    m = dict(ds=ds, method=cfg['method'], window=cfg['window'], head=cfg.get('head', 'pool'), lr=cfg['lr'],
             seq=cfg.get('seq', 20), n_cls=cfg.get('n_cls', 16), fold=cfg['fold'], mae=e.mean(), median=np.median(e), mae_cum=ec.mean(),
             uncorrected=err(0, df['gt']).mean(), const=err(const, df['gt']).mean(), best_val=cfg.get('best_val_mae'))
    for gi, gv in enumerate(GROUPS):
        m[f'g{gv:+.1f}'] = e[(df.group == gi).values].mean()
    if ds == 'arm':
        pm45 = df.group.isin([1, 5]).values
        m.update(pm45_mae=e[pm45].mean(), pm45_mae_cum=ec[pm45].mean(), pm45_uncorrected=err(0, df['gt'][pm45]).mean(),
                 pm45_const=err(const, df['gt'][pm45]).mean())
    m['ms_per_window'] = json.load(open(f'{rd}/runtime.json'))['ms_per_window']
    return m
