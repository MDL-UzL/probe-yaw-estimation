"""SegThy: rotation correction in real time (causal reconstruction).

For each evaluated frame j, the volume is reconstructed only from the frames acquired so far (W = 0: all frames
0 ... j, which can be updated incrementally in real time; W > 0: the last W frames) and frame j is re-sliced with the
predicted and the ground-truth angle. Reconstruction, validity and the common mask as in 04_correction_eval.py.
Usage: python 05_correction_causal.py <gpu> [W] [frame_step]
Output: WORK_DIR/inhouse_segthy/results/correction_causal_segthy_W<W>.csv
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
from yawest.correction import (GEOM, load_preds, load_vol, make_seg_model, pad, reconstruct, reslice,  # noqa: E402
                               rotate_poses, segthy_volume_files, slice_vol, unpad, valid2d)

OUT = config.OLD_WORK
DM = DiceMetric(include_background=False, reduction='none')
CONDS = ['rot', 'ref', 'corr_pred', 'corr_gt']


def dice(out, gt, mask):
    out, gt = out.long() * mask, gt.long() * mask
    return float(torch.nanmean(DM(F.one_hot(out, 4).permute(0, 3, 1, 2), F.one_hot(gt, 4).permute(0, 3, 1, 2))))


@torch.no_grad()
def main(gpu, W=0, step=5, run='segthy_heat_causal'):
    device = f'cuda:{gpu}'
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
                valid = valid2d(imgs)
                im, gts, masks = {c: [] for c in CONDS}, {c: [] for c in CONDS}, []
                for fj, pj in zip(frames[::step], p[::step]):
                    j = int(fj)
                    lo = 0 if W == 0 else max(0, j - W + 1)
                    rec, T_rec, cov = reconstruct(T[lo:j + 1], imgs[lo:j + 1], dict(g, n_inter=5 * (j + 1 - lo)), valid[lo:j + 1])
                    Tj = T[j:j + 1]
                    P = {'rot': Tj, 'corr_pred': rotate_poses(Tj, torch.tensor([-pj], device=device, dtype=torch.float32), g['W'], g['sp']),
                         'corr_gt': rotate_poses(Tj, -y_gt[j:j + 1], g['W'], g['sp'])}
                    P['ref'] = P['corr_gt']
                    x = {'rot': imgs[j:j + 1], 'ref': slice_vol(P['ref'], vol), 'corr_pred': reslice(rec, T_rec, P['corr_pred'], g),
                         'corr_gt': reslice(rec, T_rec, P['corr_gt'], g)}
                    masks.append(valid[j:j + 1] & valid2d(x['ref']) & (reslice(cov, T_rec, P['corr_pred'], g) > 0.5)
                                 & (reslice(cov, T_rec, P['corr_gt'], g) > 0.5))
                    for c in CONDS:
                        im[c].append(x[c])
                        gts[c].append(slice_vol(P[c], lvol, nearest=True).round())
                    del rec, cov
                mask = torch.cat(masks)
                res = dict(fold=fold, sweep=k, group=gr, n_frames=len(masks), fov=mask.float().mean().item())
                for c in CONDS:
                    x, gt = torch.cat(im[c]), torch.cat(gts[c])
                    res[f'dice_maskin_{c}'] = dice(unpad(model(pad((x * mask)[:, None]))).argmax(1), gt, mask)
                    res[f'dice_full_{c}'] = dice(unpad(model(pad(x[:, None]))).argmax(1), gt, mask)
                rows.append(res)
                print(fold, k, gr, round(res['fov'], 2), flush=True)
                torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f'{OUT}/results/correction_causal_segthy_W{W}.csv', index=False)


if __name__ == '__main__':
    main(int(sys.argv[1]), *(int(v) for v in sys.argv[2:4]))
