"""TUS-REC2024 cache for training and testing.

  cache/fan_mask_full.npy, cache/fan_mask_crop.npy   fan mask of the curvilinear probe (identical for all scans)
  cache/frames/<subj>_<scan>.npy                     cropped frames (uint8, [N, 132, 160]) of all perpendicular sweeps
  cache/vol/<subj>_<scan>.pt                         0.5 mm volume (uint8, 0 = not covered) of each straight perpendicular
                                                     sweep in a motion-aligned frame, poses and ground-truth yaw
Usage: python 02_build_cache.py <gpu> [<k> <n>]   (processes every n-th subject starting at k)
       python 02_build_cache.py selftest <gpu>
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
from yawest.tusrec import (REC_ROWS, S_PX2MM, VOX, W, VolumeSampler, crop, rot_axial, scan_files,  # noqa: E402
                           tforms_to_mm, yaw_from_T_mm)
from yawest.yaw import pca_axis, fold90  # noqa: E402

CACHE = f'{config.TUS_WORK}/cache'


def fan_mask():
    p = f'{CACHE}/fan_mask_full.npy'
    if os.path.exists(p):
        return np.load(p)
    scans = [s for s in scan_files() if '_Per_' in s[1]][::40]
    acc = sum((h5py.File(fp, 'r')['frames'][::10] > 0).mean(0) for _, _, fp, _, _ in scans)
    mask = acc / len(scans) > 0.5
    np.save(p, mask)
    np.save(f'{CACHE}/fan_mask_crop.npy', crop(mask))
    return mask


def reconstruct(frames, tforms, mask, device):
    """Nearest-voxel splatting with averaging into a 0.5 mm volume aligned with the sweep direction."""
    T_mm = tforms_to_mm(tforms)
    T = T_mm @ S_PX2MM
    centre = (T @ np.array([W / 2, 240, 0, 1.0]))[:, :3]
    f, _ = pca_axis(centre)
    if f @ (centre[-1] - centre[0]) < 0:
        f = -f
    a = T_mm[:, :3, 1].mean(0)
    x = a - (a @ f) * f
    x /= np.linalg.norm(x)
    B = np.stack([x, np.cross(f, x), f])
    top = (T @ np.array([W / 2, 0, 0, 1.0]))[:, :3].mean(0)
    ys, xs = torch.nonzero(torch.tensor(mask[:REC_ROWS], device=device), as_tuple=True)
    pix = torch.stack([xs.double(), ys.double(), torch.zeros_like(xs, dtype=torch.float64), torch.ones_like(xs, dtype=torch.float64)])
    Bt, topt = torch.tensor(B, device=device), torch.tensor(top, device=device)
    pts = [((torch.tensor(T[i], device=device) @ pix)[:3].T - topt) @ Bt.T for i in range(frames.shape[0])]
    lo = torch.stack([p.min(0).values for p in pts]).min(0).values.floor()
    hi = torch.stack([p.max(0).values for p in pts]).max(0).values
    shape = (((hi - lo) / VOX).floor().long() + 1).tolist()
    acc = torch.zeros(int(np.prod(shape)), device=device, dtype=torch.float32)
    cnt = torch.zeros_like(acc)
    for i, p in enumerate(pts):
        idx = ((p - lo) / VOX).floor().long()
        lin = (idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2]
        val = torch.tensor(frames[i, :REC_ROWS], device=device)[ys, xs].float()
        acc.index_add_(0, lin, val)
        cnt.index_add_(0, lin, torch.ones_like(val))
    vol = torch.where(cnt > 0, (acc / cnt.clamp(min=1)).round().clamp(1, 255), torch.zeros_like(acc))
    return dict(vol=vol.view(shape).to(torch.uint8).cpu().numpy(), lo=lo.cpu().numpy(), B=B, top=top,
                T_mm=T_mm.astype(np.float32), axis_motion=f)


def run(gpu, k=0, n=1):
    device = f'cuda:{gpu}'
    os.makedirs(f'{CACHE}/frames', exist_ok=True)
    os.makedirs(f'{CACHE}/vol', exist_ok=True)
    mask = fan_mask()
    gt = np.load(f'{CACHE}/gt_yaw.npz')
    scans = [s for s in scan_files() if '_Per_' in s[1]]
    subjects = sorted({s[0] for s in scans})[k::n]
    for subj, scan, fp, tp, _ in scans:
        out_f, out_v = f'{CACHE}/frames/{subj}_{scan}.npy', f'{CACHE}/vol/{subj}_{scan}.pt'
        need_v = '_L_' in scan and not os.path.exists(out_v)
        if subj not in subjects or (os.path.exists(out_f) and not need_v):
            continue
        frames = h5py.File(fp, 'r')['frames'][:]
        if not os.path.exists(out_f):
            np.save(out_f, np.ascontiguousarray(crop(frames * mask)))
        if need_v:
            d = reconstruct(frames, h5py.File(tp, 'r')['tforms'][:], mask, device)
            d['base_yaw'] = gt[f'{subj}/{scan}']
            torch.save(d, out_v)
        print(subj, scan, flush=True)


def selftest(gpu):
    """Re-slicing at theta = 0 must reproduce the acquired crop; a +30 deg rotation must change the yaw by +30 deg."""
    device = f'cuda:{gpu}'
    p = sorted(os.listdir(f'{CACHE}/vol'))[0]
    d = torch.load(f'{CACHE}/vol/{p}', weights_only=False)
    real = np.load(f'{CACHE}/frames/{p[:-3]}.npy')
    vs = VolumeSampler(d, device)
    idx = torch.arange(50, vs.n - 50, 25, device=device)
    img, cov = vs.slice(idx, torch.zeros(len(idx)))
    m = np.load(f'{CACHE}/fan_mask_crop.npy')
    r, s = real[idx.cpu().numpy()].astype(np.float64), img.float().cpu().numpy()
    cc = [np.corrcoef(r[i][m], s[i][m])[0, 1] for i in range(len(r))]
    print(f'{p}: correlation re-slice(theta=0) vs. acquired crop: median {np.median(cc):.3f}, min {np.min(cc):.3f}')
    T = d['T_mm'].astype(np.float64)
    dy = fold90(yaw_from_T_mm(T @ rot_axial(30.0).numpy()[0], d['axis_motion']) - yaw_from_T_mm(T, d['axis_motion']))
    print(f'yaw change for +30 deg: {dy.mean():.4f} (SD {dy.std():.4f})')


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest(int(sys.argv[2]))
    else:
        run(int(sys.argv[1]), *(int(v) for v in sys.argv[2:4]))
