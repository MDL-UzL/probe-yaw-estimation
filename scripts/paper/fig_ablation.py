"""Ablations (5-fold CV, causal): window length (heatmap regression) and number of bins (classification), forearm and
SegThy -> WORK_DIR/paper/fig_ablation.pdf, ablation.csv"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from yawest.metrics import old_run_metrics  # noqa: E402

SEQS, NCLS = [1, 5, 10, 20, 40], [4, 8, 16, 32, 64]
COL, LAB = {'arm': 'tab:blue', 'segthy': 'tab:orange'}, {'arm': 'forearm', 'segthy': 'SegThy'}


def stats(name):
    m = [old_run_metrics(rd) for rd in sorted(glob.glob(f'{config.OLD_WORK}/runs/{name}_f[0-4]')) if os.path.exists(f'{rd}/runtime.json')]
    assert len(m) == 5, (name, len(m))
    v = np.array([x['mae'] for x in m])
    return v.mean(), v.std(ddof=1)


def main():
    rows = []
    for ds in ['arm', 'segthy']:
        for q in SEQS:
            rows.append(dict(ds=ds, ablation='seq_len', value=q, **dict(zip(['mae', 'sd'], stats(f'{ds}_heat_causal' + ('' if q == 20 else f'_seq{q}'))))))
        for c in NCLS:
            rows.append(dict(ds=ds, ablation='n_classes', value=c, **dict(zip(['mae', 'sd'], stats(f'{ds}_cls_causal' + ('' if c == 16 else f'_cls{c}'))))))
    df = pd.DataFrame(rows)
    df.round(3).to_csv(f'{config.PAPER_WORK}/ablation.csv', index=False)
    print(df.round(2).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 1.8))
    for ds in ['arm', 'segthy']:
        for a, abl, xs in [(ax[0], 'seq_len', SEQS), (ax[1], 'n_classes', NCLS)]:
            d = df[(df.ds == ds) & (df.ablation == abl)].sort_values('value')
            a.errorbar(d.value, d.mae, yerr=d.sd, color=COL[ds], marker='o', ms=2.5, lw=0.9, capsize=1.5, label=LAB[ds])
            a.set_xscale('log', base=2)
            a.set_xticks(xs)
            a.set_xticklabels([str(x) for x in xs])
        ax[1].axhline(df[(df.ds == ds) & (df.ablation == 'seq_len') & (df.value == 20)].mae.item(), color=COL[ds], ls=':', lw=0.8)
    ax[0].set(xlabel='window length (frames)', ylabel='yaw error ($^\\circ$)')
    ax[0].set_title('(a) heatmap regression', fontsize=7)
    ax[1].set(xlabel='number of classes')
    ax[1].set_title('(b) classification (dotted: heatmap)', fontsize=7)
    ax[0].legend(fontsize=6, frameon=False)
    for a in ax:
        a.tick_params(labelsize=6)
        a.xaxis.label.set_size(7)
        a.yaxis.label.set_size(7)
        a.set_ylim(bottom=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{config.PAPER_WORK}/fig_ablation.pdf')


if __name__ == '__main__':
    main()
