"""Figure: TUS-REC2024 real probe rotation -> WORK_DIR/paper/fig_tusrec_<run>.pdf

(a) median prediction vs. median ground truth per test sweep (all folds); (b) ground truth and causal per-frame
predictions over the frame index for two C/S-shaped sweeps (10th and 60th percentile of the ground-truth yaw).
Usage: python fig_tusrec.py [run]   (default: heat_causal_real50)
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else 'heat_causal_real50'
    df = pd.concat([pd.read_csv(p, dtype={'subject': str}) for p in sorted(glob.glob(f'{config.TUS_WORK}/runs/{run}_f[0-4]/pred_real.csv'))])
    sw = df.groupby(['subject', 'scan']).agg(gt=('gt', 'median'), pred=('pred', 'median')).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax[0].scatter(sw['gt'], sw['pred'], s=3, alpha=0.5, lw=0, color='tab:blue')
    ax[0].plot([-70, 30], [-70, 30], 'k--', lw=0.6)
    ax[0].set(xlim=[-70, 30], ylim=[-70, 30], xlabel='GT yaw (°)', ylabel='Predicted yaw (°)')
    ax[0].set_title('(a) per sweep', fontsize=7)
    med = df[df.scan.str.contains('_C_|_S_')].groupby(['subject', 'scan'])['gt'].median().sort_values()
    for (s, scan), c in zip([med.index[int(0.1 * len(med))], med.index[int(0.6 * len(med))]], ['tab:red', 'tab:green']):
        g = df[(df.subject == s) & (df.scan == scan)].sort_values('frame')
        shape = {'C': 'C-shaped', 'S': 'S-shaped'}[scan.split('_')[2]]
        ax[1].plot(g.frame, g['gt'], color=c, lw=1.0, label=f'GT, subject {int(s)}, {shape}')
        ax[1].plot(g.frame, g.pred, color=c, lw=0.6, ls=':', label='prediction')
    ax[1].set(xlabel='Frame', ylabel='Yaw (°)')
    ax[1].set_title('(b) C/S sweeps', fontsize=7)
    ax[1].legend(fontsize=4.5, ncol=2, loc='lower right', frameon=False)
    for a in ax:
        a.tick_params(labelsize=6)
        a.xaxis.label.set_size(7)
        a.yaxis.label.set_size(7)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{config.PAPER_WORK}/fig_tusrec_{run}.pdf')


if __name__ == '__main__':
    main()
