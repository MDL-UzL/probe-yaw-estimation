"""Figure: guidance and corrected preview (heatmap regression, causal window) -> WORK_DIR/paper/fig_guidance.pdf

Rows: forearm, real -45 deg sweep (group 1); SegThy, +45 deg group (group 5). The example is the test sweep with the median
per-frame angle error of its group (no selection of favourable cases); shown frame: 120.
(a) yaw over frames: ground truth, causal per-frame prediction and causal mean of the last 15 predictions, from which both
    the guidance (rotation towards 0 deg, i.e. image plane perpendicular to the anatomical axis) and the preview are derived.
(b) acquired frame; (c) preview: reconstruction of the complete rotated sweep re-sliced to 0 deg with the same estimate,
    grey: not covered; (d) reference: forearm: straight sweep of the same subject reconstructed and
    re-sliced to 0 deg; SegThy: target plane extracted from the volume.
Contours in (b) and (d): SegThy annotations (thyroid, carotid artery, jugular vein); forearm bone surface if label caches
WORK_DIR/inhouse_segthy/cache/arm/segs_<g>_<k>.npy (uint8 [200, 800, 611], groups 1 and 3) are available.
Final size = text width (331 bp, 116.8 mm), all fonts 7 pt, TrueType fonts in the PDF. The forearm panels are cropped at the
bottom (same rows for (b)-(d), see arm_crop); the FOV refers to the complete target plane.
Usage: python fig_guidance.py <gpu> [--select frame|runmean]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config  # noqa: E402
from yawest.correction import GEOM, SMOOTH, load_vol, reconstruct, reslice, rotate_poses, segthy_volume_files, slice_vol, valid2d  # noqa: E402
from yawest.yaw import fold90  # noqa: E402

GROUPS = [-67.5, -45, -22.5, 0, 22.5, 45, 67.5]
FRAME = 120
OLD = config.OLD_WORK
TEXTWIDTH_IN = 331 / 72
OI = dict(black='#000000', green='#009E73', sky='#56B4E9', yellow='#F0E442', blue='#0072B2', vermillion='#D55E00',
          purple='#CC79A7')
STRUCT = {'segthy': [(1, 'thyroid', OI['green']), (2, 'carotid artery', OI['purple']), (3, 'jugular vein', OI['sky'])],
          'arm': [(1, 'bone surface', OI['yellow'])]}


def pick(ds, group, crit):
    cands = []
    for rd in sorted(glob.glob(f'{OLD}/runs/{ds}_heat_causal_f[0-4]')):
        fold = json.load(open(f'{rd}/config.json'))['fold']
        df = pd.read_csv(f'{rd}/pred_test.csv')
        for k, d in df[df.group == group].groupby('sweep'):
            d = d.sort_values('frame')
            p = d.pred if crit == 'frame' else d.pred.expanding().mean()
            cands.append((float(np.abs(fold90(p - d['gt'])).mean()), fold, int(k), d))
    cands.sort(key=lambda c: c[0])
    return cands[len(cands) // 2][1:]


@torch.no_grad()
def compute(ds, group, crit, device):
    fold, k, d = pick(ds, group, crit)
    yaw = np.load(f'{OLD}/cache/{ds}/yaw.npz')
    fr = d.frame.to_numpy()
    cum = d.pred.expanding().mean().to_numpy()
    last = d.pred.rolling(SMOOTH, min_periods=1).mean().to_numpy()
    j = FRAME
    p_cum, p_corr = float(cum[fr == j][0]), float(last[fr == j][0])
    g = GEOM[ds]
    lab_b = lab_d = None
    if ds == 'arm':
        Tss, imgss = torch.load(config.INHOUSE_ROT, mmap=True, weights_only=False)
        half = lambda x, m='bilinear': F.interpolate(x[:, None].float(), size=(g['H'], g['W']), mode=m)[:, 0]  # noqa: E731
        T, imgs = Tss[group][k].to(device).float(), half(imgss[group][k][:, 0].to(device))
        T0, imgs0 = Tss[3][k].to(device).float(), half(imgss[3][k][:, 0].to(device))
        v0 = valid2d(imgs0)
        P_ref = rotate_poses(T0[j:j + 1], torch.tensor([-float(yaw[f'rel_3_{k:02d}'][j])], device=device), g['W'], g['sp'])
        rec0, T_rec0, cov0 = reconstruct(T0, imgs0, g, valid=v0)
        ref, ref_cov = reslice(rec0, T_rec0, P_ref, g)[0], reslice(cov0, T_rec0, P_ref, g)[0] > 0.5
        del rec0, cov0
        segp = lambda gr: f'{OLD}/cache/arm/segs_{gr}_{k:02d}.npy'  # noqa: E731
        if os.path.exists(segp(group)) and os.path.exists(segp(3)):
            lab_b = half(torch.tensor(np.load(segp(group))[j:j + 1], device=device), 'nearest')[0]
            recl, T_recl, _ = reconstruct(T0, half(torch.tensor(np.load(segp(3)), device=device), 'nearest') * 255.0, g, valid=v0)
            lab_d = reslice(recl, T_recl, P_ref, g)[0] > 127.5
            del recl
        torch.cuda.empty_cache()
    else:
        T = torch.tensor(np.load(f'{OLD}/cache/segthy/Ts_{group}_{k:02d}.npy'), device=device)
        imgs = torch.tensor(np.load(f'{OLD}/cache/segthy/imgs_{group}_{k:02d}.npy'), device=device).float()
        lab_b = torch.tensor(np.load(f'{OLD}/cache/segthy/segs_{group}_{k:02d}.npy')[j], device=device)
        us, lab = segthy_volume_files()
        P_ref = rotate_poses(T[j:j + 1], torch.tensor([-float(yaw[f'abs_{group}_{k:02d}'][j])], device=device), g['W'], g['sp'])
        ref = slice_vol(P_ref, load_vol(us[k], device))[0]
        ref_cov = valid2d(ref[None])[0]
        lab_d = slice_vol(P_ref, load_vol(lab[k], device), nearest=True)[0].round()
    rec, T_rec, cov = reconstruct(T, imgs, g)
    Pc = rotate_poses(T[j:j + 1], torch.tensor([-p_corr], device=device), g['W'], g['sp'])
    c = lambda t: None if t is None else t.float().cpu().numpy()  # noqa: E731
    cmask = reslice(cov, T_rec, Pc, g)[0] > 0.5
    z = dict(frame=fr, gt=d['gt'].to_numpy(), pred=d.pred.to_numpy(), last=last, acq=c(imgs[j]), lab_b=c(lab_b),
             corr=c(reslice(rec, T_rec, Pc, g)[0]), cmask=c(cmask), ref=c(ref), ref_cov=c(ref_cov), lab_d=c(lab_d))
    meta = dict(fold=int(fold), sweep=int(k), group=GROUPS[group], frame=FRAME, gt_sweep_mean=float(d['gt'].mean()),
                running_mean_at_frame=round(p_cum, 2), last15_at_frame=round(p_corr, 2), guidance=round(-p_corr, 1),
                fov=round(float(cmask.float().mean()), 3))
    return z, meta


def signed(v):
    return f'{v:+.0f}'.replace('-', '−')


FS = 7
CROP_MARGIN = 20      # rows kept below the crop line of the forearm panels (0.125 mm per row)


def arm_crop(z):
    """Common crop row for the forearm panels (b)-(d), which show only the acoustic shadow below the bone further down.

    Profile = row mean of the three images (uncovered pixels excluded), smoothed over 15 rows. Background = median of the
    lower image half, spread = 1.4826 * MAD there. Structure end = lowest row with profile > background + 3 * spread.
    Contour end = lowest row of the bone contour in (b) or (d), if available. Crop = max of both + CROP_MARGIN."""
    st = np.stack([z['acq'], np.where(z['cmask'] > 0.5, z['corr'], np.nan), np.where(z['ref_cov'] > 0.5, z['ref'], np.nan)])
    prof = np.convolve(np.nanmean(st, axis=(0, 2)), np.ones(15) / 15, mode='same')
    H = len(prof)
    bottom = prof[H // 2:]
    bg = float(np.median(bottom))
    spread = float(1.4826 * np.median(np.abs(bottom - bg)))
    above = np.nonzero(prof[:H - 7] > bg + 3 * spread)[0]
    struct_end = int(above.max()) if len(above) else 0
    rows = [np.nonzero((np.round(z[k]) > 0).any(1))[0] for k in ('lab_b', 'lab_d') if z[k] is not None]
    label_end = max([int(r.max()) for r in rows if len(r)], default=0)
    cut = min(H, max(struct_end, label_end) + 1 + CROP_MARGIN)
    return dict(rows_total=H, struct_end_row=struct_end, label_end_row=label_end, cut_row=cut, kept_fraction=round(cut / H, 3))


def place_box(fig, ax, text, curves, **kw):
    """Put the guidance box where it hides no curve (the dotted guidance line counts only as a tie-breaker)."""
    renderer = fig.canvas.get_renderer()
    pts = []
    for x, y in curves:
        xf = np.linspace(x.min(), x.max(), 2000)
        pts.append(np.c_[xf, np.interp(xf, x, y)])
    pts = ax.transData.transform(np.concatenate(pts))
    vline = ax.transData.transform([[FRAME, ax.get_ylim()[0]]])[0][0]
    best = None
    for x, y, ha, va in [(0.02, 0.04, 'left', 'bottom'), (0.98, 0.04, 'right', 'bottom'), (0.02, 0.96, 'left', 'top'),
                         (0.98, 0.96, 'right', 'top'), (0.30, 0.04, 'left', 'bottom'), (0.70, 0.96, 'right', 'top')]:
        t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, **kw)
        bb = t.get_window_extent(renderer).expanded(1.04, 1.10)
        n_pts = int(((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum())
        score = 2 * n_pts + int(bb.x0 <= vline <= bb.x1)
        if best is None or score < best[0]:
            if best is not None:
                best[1].remove()
            best = (score, t, n_pts)
        else:
            t.remove()
        if score == 0:
            break
    return best[2]


def plot(rows):
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                         'legend.fontsize': FS, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans',
                         'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5})
    zs = {ds: z for ds, z, _ in rows}
    crop = arm_crop(zs['arm'])
    W, left, right, pw, g1, g2 = TEXTWIDTH_IN, 0.36, 0.01, 1.05, 0.07, 0.035
    iw = (W - left - right - pw - g1 - 2 * g2) / 3
    ih = {'arm': iw * crop['cut_row'] / zs['arm']['acq'].shape[1], 'segthy': iw * 200 / 300}
    top_leg, title_h, head_h, gap, bottom = 0.15, 0.13, 0.125, 0.035, 0.26
    Hfig = top_leg + title_h + head_h + ih['arm'] + gap + title_h + ih['segthy'] + bottom
    fig = plt.figure(figsize=(W, Hfig))
    rect = lambda x, y, w, h: [x / W, y / Hfig, w / W, h / Hfig]  # noqa: E731
    y_top = {'arm': Hfig - top_leg - title_h - head_h, 'segthy': bottom + ih['segthy']}
    titles = {'arm': 'Forearm, real sweep (tracked {}°)', 'segthy': 'SegThy, simulated rotation ({}°)'}
    for r, (ds, z, m) in enumerate(rows):
        yt = y_top[ds]
        a = fig.add_axes(rect(left, yt - ih[ds], pw, ih[ds]))
        a.plot(z['frame'], z['pred'], color=OI['blue'], lw=0.6, ls=(0, (2.5, 1.5)), alpha=0.8)
        a.plot(z['frame'], z['gt'], color=OI['black'], lw=1.1)
        a.plot(z['frame'], z['last'], color=OI['vermillion'], lw=1.5)
        a.axvline(FRAME, color='0.25', lw=0.9, ls=':')
        a.plot([FRAME], [m['last15_at_frame']], 'o', ms=3, color=OI['vermillion'], mec='k', mew=0.4, zorder=5)
        lo = min(z['gt'].min(), z['pred'].min(), z['last'].min()) - 1
        hi = max(z['gt'].max(), z['pred'].max(), z['last'].max()) + 1
        a.set_ylim(5 * np.floor(lo / 5), 5 * np.ceil(hi / 5))
        a.set_xlim(z['frame'].min(), z['frame'].max())
        a.set_xticks([50, 100, 150, 200])
        a.yaxis.set_major_locator(MultipleLocator(10))
        a.set_ylabel('yaw (°)', labelpad=1)
        if r == 1:
            a.set_xlabel('frame', labelpad=1)
        else:
            a.tick_params(labelbottom=False)
        a.tick_params(length=2, pad=1.2)
        place_box(fig, a, f'rotate {signed(-m["last15_at_frame"])}°',
                  [(z['frame'], z['pred']), (z['frame'], z['gt']), (z['frame'], z['last'])], fontsize=FS, fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=OI['vermillion'], lw=0.7))
        fig.text(0.02 / W, (yt + (head_h if r == 0 else 0) + 0.025) / Hfig, titles[ds].format(signed(m['gt_sweep_mean'])),
                 fontweight='bold', va='bottom', ha='left')
        vmax = np.percentile(z['ref'][z['ref'] > 0], 99.5)
        panels = [(z['acq'], z['lab_b']), (np.ma.masked_where(z['cmask'] < 0.5, z['corr']), None),
                  (np.ma.masked_where(z['ref_cov'] < 0.5, z['ref']), z['lab_d'])]
        for c, (img, lab) in enumerate(panels):
            ax = fig.add_axes(rect(left + pw + g1 + c * (iw + g2), yt - ih[ds], iw, ih[ds]))
            ax.set_facecolor('0.72')
            ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, interpolation='bilinear', aspect='auto')
            if lab is not None:
                for v, _, col in STRUCT[ds]:
                    mk = (np.round(lab) == v).astype(float)
                    if mk.any():
                        ax.contour(mk, levels=[0.5], colors=[col], linewidths=0.6)
            if ds == 'arm':
                ax.set_ylim(crop['cut_row'] - 0.5, -0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if c == 1:
                ax.text(0.03, 0.04, f'FOV {100 * m["fov"]:.0f}%', transform=ax.transAxes, fontsize=FS,
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))
            if r == 0:
                ax.set_title(['(b) acquired', '(c) corrected', '(d) reference'][c], pad=2)
        if r == 0:
            a.set_title('(a) yaw', pad=2)
    curves = [Line2D([], [], color=OI['black'], lw=1.1, label='ground truth'),
              Line2D([], [], color=OI['blue'], lw=0.8, ls=(0, (2.5, 1.5)), label='per frame'),
              Line2D([], [], color=OI['vermillion'], lw=1.5, label='mean of last 15'),
              Line2D([], [], color='0.25', lw=0.9, ls=':', label='guidance frame')]
    fig.legend(handles=curves, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
               columnspacing=1.2, handletextpad=0.4, borderaxespad=0.0, borderpad=0.05)
    structs = [Line2D([], [], color=col, lw=1.3, label=name) for ds in ('arm', 'segthy') if zs[ds]['lab_b'] is not None
               for _, name, col in STRUCT[ds]]
    fig.legend(handles=structs, loc='lower right', ncol=4, frameon=False, bbox_to_anchor=(1 - right / W, 0.0), handlelength=1.1,
               columnspacing=0.8, handletextpad=0.3, borderaxespad=0.0, borderpad=0.05)
    return fig, dict(crop_arm=crop, size_mm=[round(W * 25.4, 1), round(Hfig * 25.4, 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gpu', nargs='?', default='0')
    ap.add_argument('--select', default='frame', choices=['frame', 'runmean'])
    args = ap.parse_args()
    rows, meta = [], {}
    for ds, group in [('arm', 1), ('segthy', 5)]:
        z, m = compute(ds, group, args.select, f'cuda:{args.gpu}')
        rows.append((ds, z, m))
        meta[ds] = m
    fig, meta['layout'] = plot(rows)
    fig.savefig(f'{config.PAPER_WORK}/fig_guidance.pdf')
    fig.savefig(f'{config.PAPER_WORK}/fig_guidance.png', dpi=300)
    json.dump(meta, open(f'{config.PAPER_WORK}/fig_guidance.json', 'w'), indent=1)
    print(meta)


if __name__ == '__main__':
    main()
