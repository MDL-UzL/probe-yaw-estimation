"""Rotation correction with predicted angles (offline: reconstruction of the complete rotated sweep).

For each test sweep (fold-wise predictions of runs/<run>_f<k>/pred_test.csv) and rotation group:
  rot        rotated sweep as acquired
  corr_pred  reconstruction of the rotated sweep, re-sliced with the predicted angle
             (causal mean of the last 15 per-frame predictions)
  corr_gt    as corr_pred with the ground-truth angle
  ref        SegThy: target plane extracted from the original volume; forearm: straight (0 deg) sweep of the subject
Mask: identical pixels for all conditions (geometric coverage of both corrected planes and valid pixels of ref/rot).
SegThy: Dice of the three foreground classes with the fold's segmentation model; label maps for each plane from the
        label volume. 'maskin': all conditions see only the masked pixels; 'full': full image input, masked evaluation.
Forearm: SSIM to the straight sweep. Target angle: SegThy 0 deg; forearm yaw of the straight sweep at the same frame.
Usage: python 04_correction_eval.py <segthy|arm> <run prefix> <gpu> [frame_step]
Output: WORK_DIR/inhouse_segthy/results/correction_<ds>.csv
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from monai.metrics import DiceMetric  # noqa: E402

import config  # noqa: E402
from yawest.correction import (GEOM, load_preds, load_vol, make_seg_model, masked_ssim, pad, reconstruct,  # noqa: E402
                               reslice, rotate_poses, segthy_volume_files, slice_vol, unpad, valid2d)

OUT = config.OLD_WORK
DM = DiceMetric(include_background=False, reduction='none')


def dice(out, gt, mask):
    out, gt = out.long() * mask, gt.long() * mask
    return float(torch.nanmean(DM(F.one_hot(out, 4).permute(0, 3, 1, 2), F.one_hot(gt, 4).permute(0, 3, 1, 2))))


@torch.no_grad()
def eval_segthy(run, device, step):
    g = GEOM['segthy']
    us, lab = segthy_volume_files()
    yaw = np.load(f'{OUT}/cache/segthy/yaw.npz')
    rows = []
    for fold in range(5):
        model = make_seg_model(device)
        model.load_state_dict(torch.load(f'{OUT}/seg/segthy_seg_f{fold}.pt', weights_only=False)['state'])
        model.eval()
        preds = load_preds(run, fold)
        for k in sorted({k for k, _ in preds}):
            vol, lvol = load_vol(us[k], device), load_vol(lab[k], device)
            for gr in range(7):
                frames, p = preds[(k, gr)]
                T = torch.tensor(np.load(f'{OUT}/cache/segthy/Ts_{gr}_{k:02d}.npy'), device=device)
                imgs = torch.tensor(np.load(f'{OUT}/cache/segthy/imgs_{gr}_{k:02d}.npy'), device=device).float()
                y_gt = torch.tensor(yaw[f'abs_{gr}_{k:02d}'], device=device)
                rec, T_rec, cov = reconstruct(T, imgs, g)
                sel = frames[::step]
                p_sel = torch.tensor(p[::step], device=device, dtype=torch.float32)
                P = {'rot': T[sel], 'corr_pred': rotate_poses(T[sel], -p_sel, g['W'], g['sp']),
                     'corr_gt': rotate_poses(T[sel], -y_gt[sel], g['W'], g['sp'])}
                P['ref'] = P['corr_gt']
                im = {'rot': imgs[sel], 'ref': slice_vol(P['ref'], vol), 'corr_pred': reslice(rec, T_rec, P['corr_pred'], g),
                      'corr_gt': reslice(rec, T_rec, P['corr_gt'], g)}
                mask = (valid2d(im['rot']) & valid2d(im['ref']) & (reslice(cov, T_rec, P['corr_pred'], g) > 0.5)
                        & (reslice(cov, T_rec, P['corr_gt'], g) > 0.5))
                res = dict(fold=fold, sweep=k, group=gr, n_frames=len(sel), fov=mask.float().mean().item(),
                           abs_err_mean=float((p_sel - y_gt[sel]).abs().mean()))
                for c, x in im.items():
                    gt = slice_vol(P[c], lvol, nearest=True).round()
                    res[f'dice_maskin_{c}'] = dice(unpad(model(pad((x * mask)[:, None]))).argmax(1), gt, mask)
                    res[f'dice_full_{c}'] = dice(unpad(model(pad(x[:, None]))).argmax(1), gt, mask)
                rows.append(res)
                print(fold, k, gr, round(res['fov'], 2), {c: round(res[f'dice_maskin_{c}'], 3) for c in im}, flush=True)
                del rec, cov
                torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def eval_arm(run, device, step):
    g = GEOM['arm']
    Tss, imgss = torch.load(config.INHOUSE_ROT, mmap=True, weights_only=False)
    yaw = np.load(f'{OUT}/cache/arm/yaw.npz')
    half = lambda x: F.interpolate(x[:, None].float(), size=(g['H'], g['W']), mode='bilinear', align_corners=False)[:, 0]  # noqa: E731
    rows = []
    for fold in range(5):
        preds = load_preds(run, fold)
        for k in sorted({k for k, _ in preds}):
            ref_all = half(imgss[3][k][:, 0].to(device))
            y_ref = torch.tensor(yaw[f'rel_3_{k:02d}'], device=device)
            for gr in [0, 1, 2, 4, 5, 6]:
                frames, p = preds[(k, gr)]
                T, imgs = Tss[gr][k].to(device).float(), half(imgss[gr][k][:, 0].to(device))
                y_gt = torch.tensor(yaw[f'rel_{gr}_{k:02d}'], device=device)
                rec, T_rec, cov = reconstruct(T, imgs, g)
                sel = frames[::step]
                p_sel = torch.tensor(p[::step], device=device, dtype=torch.float32)
                P_pred = rotate_poses(T[sel], y_ref[sel] - p_sel, g['W'], g['sp'])
                P_gt = rotate_poses(T[sel], y_ref[sel] - y_gt[sel], g['W'], g['sp'])
                im = {'rot': imgs[sel], 'ref': ref_all[sel], 'corr_pred': reslice(rec, T_rec, P_pred, g),
                      'corr_gt': reslice(rec, T_rec, P_gt, g)}
                mask = (valid2d(im['rot']) & valid2d(im['ref']) & (reslice(cov, T_rec, P_pred, g) > 0.5)
                        & (reslice(cov, T_rec, P_gt, g) > 0.5))
                res = dict(fold=fold, sweep=k, group=gr, real=gr in (1, 5), n_frames=len(sel), fov=mask.float().mean().item(),
                           abs_err_mean=float((p_sel - y_gt[sel]).abs().mean()))
                for c in ['rot', 'corr_pred', 'corr_gt']:
                    res[f'ssim_{c}'] = masked_ssim(im['ref'][:, None], im[c][:, None], mask[:, None])
                rows.append(res)
                print(fold, k, gr, {c: round(res[f'ssim_{c}'], 3) for c in ['rot', 'corr_pred', 'corr_gt']}, flush=True)
                del rec, cov
                torch.cuda.empty_cache()
    return rows


def main():
    ds, run, gpu = sys.argv[1], sys.argv[2], int(sys.argv[3])
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    rows = (eval_segthy if ds == 'segthy' else eval_arm)(run, f'cuda:{gpu}', step)
    pd.DataFrame(rows).to_csv(f'{OUT}/results/correction_{ds}.csv', index=False)


if __name__ == '__main__':
    main()
