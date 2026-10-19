"""Figure: guidance and corrected preview (heatmap regression, causal window) -> WORK_DIR/paper/fig_guidance.pdf

Rows: forearm, real -45 deg sweep; SegThy, +45 deg group. The example is the test sweep with the median angle error of
its group (no selection of favourable cases). (a) yaw over frames: ground truth, causal per-frame prediction and
running mean, guidance at the marked frame; (b) acquired frame; (c) preview re-sliced with the running-mean prediction
from the reconstruction of the complete sweep, grey: not covered; (d) reference.
Usage: python fig_guidance.py <gpu>
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config  # noqa: E402
from yawest.correction import GEOM, load_vol, reconstruct, reslice, rotate_poses, segthy_volume_files, slice_vol  # noqa: E402

GROUPS = [-67.5, -45, -22.5, 0, 22.5, 45, 67.5]
FRAME = 120
OLD = config.OLD_WORK


def pick(ds, group):
    cands = []
    for rd in sorted(glob.glob(f'{OLD}/runs/{ds}_heat_causal_f[0-4]')):
        fold = json.load(open(f'{rd}/config.json'))['fold']
        df = pd.read_csv(f'{rd}/pred_test.csv')
        for k, d in df[df.group == group].groupby('sweep'):
            cands.append(((d.pred - d['gt']).abs().mean(), fold, int(k), d.sort_values('frame')))
    cands.sort(key=lambda c: c[0])
    return cands[len(cands) // 2][1:]


@torch.no_grad()
def row_images(ds, k, group, d, device):
    yaw = np.load(f'{OLD}/cache/{ds}/yaw.npz')
    run_mean = d.pred.expanding().mean().to_numpy()
    j = FRAME
    p_j = float(run_mean[d.frame.to_numpy() == j][0])
    g = GEOM[ds]
    if ds == 'arm':
        Tss, imgss = torch.load(config.INHOUSE_ROT, mmap=True, weights_only=False)
        half = lambda x: F.interpolate(x[:, None].float(), size=(g['H'], g['W']), mode='bilinear', align_corners=False)[:, 0]  # noqa: E731
        T, imgs = Tss[group][k].to(device).float(), half(imgss[group][k][:, 0].to(device))
        ref = half(imgss[3][k][j:j + 1, 0].to(device))[0]
        target = float(yaw[f'rel_3_{k:02d}'][j])
    else:
        T = torch.tensor(np.load(f'{OLD}/cache/segthy/Ts_{group}_{k:02d}.npy'), device=device)
        imgs = torch.tensor(np.load(f'{OLD}/cache/segthy/imgs_{group}_{k:02d}.npy'), device=device).float()
        y_gt = float(yaw[f'abs_{group}_{k:02d}'][j])
        ref = slice_vol(rotate_poses(T[j:j + 1], torch.tensor([-y_gt], device=device), g['W'], g['sp']),
                        load_vol(segthy_volume_files()[0][k], device))[0]
        target = 0.0
    Tc = rotate_poses(T[j:j + 1], torch.tensor([target - p_j], device=device), g['W'], g['sp'])
    rec, T_rec, cov = reconstruct(T, imgs, g)
    return (imgs[j].cpu().numpy(), reslice(rec, T_rec, Tc, g)[0].cpu().numpy(), (reslice(cov, T_rec, Tc, g)[0] > 0.5).cpu().numpy(),
            ref.cpu().numpy(), p_j, target, run_mean)


def main():
    device = f"cuda:{sys.argv[1] if len(sys.argv) > 1 else 0}"
    rows = [('arm', 1, 'Forearm, real $-45^\\circ$ sweep'), ('segthy', 5, 'SegThy, simulated $+45^\\circ$')]
    fig, ax = plt.subplots(2, 4, figsize=(7.0, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1, 1, 1]))
    meta = {}
    for r, (ds, group, title) in enumerate(rows):
        fold, k, d = pick(ds, group)
        rot, corr, covmask, ref, p_j, target, run_mean = row_images(ds, k, group, d, device)
        a = ax[r, 0]
        a.plot(d.frame, d['gt'], 'k-', lw=1.0, label='ground truth')
        a.plot(d.frame, d.pred, color='tab:blue', lw=0.5, alpha=0.6, label='per frame')
        a.plot(d.frame, run_mean, color='tab:red', lw=1.0, label='running mean')
        a.axvline(FRAME, color='0.5', lw=0.5, ls=':')
        a.text(0.03, 0.06, f'guidance: rotate {target - p_j:+.0f}$^\\circ$', transform=a.transAxes, fontsize=6,
               bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.6', lw=0.4))
        a.set_ylabel('yaw ($^\\circ$)', fontsize=6)
        a.set_xlabel('frame', fontsize=6)
        a.set_title(title, fontsize=6.5, loc='left')
        a.tick_params(labelsize=5)
        if r == 0:
            a.legend(fontsize=4.5, frameon=False, loc='upper right')
        vmax = np.percentile(ref[ref > 0], 99.5)
        for c, (img, lab) in enumerate([(rot, 'acquired'), (corr, 'corrected preview'), (ref, 'reference')], start=1):
            ax[r, c].set_facecolor('0.75')
            ax[r, c].imshow(np.ma.masked_where(~covmask, img) if c == 2 else img, cmap='gray', vmin=0, vmax=vmax, interpolation='bilinear')
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(lab, fontsize=6.5)
        ax[r, 2].text(0.02, 0.03, f'FOV {100 * covmask.mean():.0f}%', transform=ax[r, 2].transAxes, fontsize=5.5,
                      bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))
        meta[ds] = dict(fold=int(fold), sweep=int(k), group=GROUPS[group], frame=FRAME, guidance=round(target - p_j, 1),
                        fov=round(float(covmask.mean()), 3))
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    fig.savefig(f'{config.PAPER_WORK}/fig_guidance.pdf')
    json.dump(meta, open(f'{config.PAPER_WORK}/fig_guidance.json', 'w'), indent=1)
    print(meta)


if __name__ == '__main__':
    main()
