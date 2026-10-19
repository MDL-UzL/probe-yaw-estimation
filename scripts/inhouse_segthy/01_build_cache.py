"""Cache of the rotation datasets (in-house forearm 'arm', SegThy) for training and evaluation.

Input: DATA_ROOT/inhouse/data_rotation.pth and DATA_ROOT/segthy/data_rotation_segthy.pth (scripts/data/prepare_*.py),
7 rotation groups [-67.5, -45, -22.5, 0, 22.5, 45, 67.5] x sweeps x 200 frames.
Output in WORK_DIR/inhouse_segthy/cache/<ds>/:
  imgs_<g>_<k>.npy  uint8 [200, H, W] (forearm resized to 400 x 300; SegThy 200 x 300)
  segs_<g>_<k>.npy  uint8 [200, 200, 300] (SegThy only)
  Ts_<g>_<k>.npy    float32 [200, 4, 4]
  yaw.npz           rel_<g>_<k>: yaw w.r.t. the sweep axis of the straight (0 deg) sweep of the same subject/volume
                    (used for all experiments); abs_<g>_<k>: Euler angle of T . T_center (equal to rel for SegThy)
  meta.json         subject of each sweep
Usage: python 01_build_cache.py <arm|segthy>
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pytorch3d.transforms import matrix_to_euler_angles  # noqa: E402

import config  # noqa: E402
from yawest.yaw import pca_axis, yaw_deg  # noqa: E402

GROUPS = [-67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5]
CFG = {'arm': dict(path=config.INHOUSE_ROT, H=800, W=611, spacing=0.062466248869895935, resize=(400, 300),
                   subject=lambda k: k, real_groups=[1, 3, 5]),
       'segthy': dict(path=config.SEGTHY_ROT, H=200, W=300, spacing=1.0, resize=None, subject=lambda k: k // 2,
                      real_groups=[])}


def frames_axes(T, H, W, sp):
    T = np.asarray(T, dtype=np.float64)
    a = T[:, :3, 0] / np.linalg.norm(T[:, :3, 0], axis=1, keepdims=True)
    l = T[:, :3, 1] / np.linalg.norm(T[:, :3, 1], axis=1, keepdims=True)
    n = np.cross(a, l)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return a, n, (T @ np.array([H / 2 * sp, W / 2 * sp, 0, 1.0]))[:, :3]


def main(ds):
    c = CFG[ds]
    od = f'{config.OLD_WORK}/cache/{ds}'
    os.makedirs(od, exist_ok=True)
    data = torch.load(c['path'], mmap=True, weights_only=False)
    Tss, imgss = data[0], data[1]
    segss = data[2] if len(data) > 2 else None
    n_sweeps = len(Tss[0])
    Tc = torch.eye(4)
    Tc[1, 3] = c['W'] * c['spacing'] / 2
    yaws = {}
    for k in range(n_sweeps):
        _, _, centre0 = frames_axes(Tss[3][k], c['H'], c['W'], c['spacing'])
        f, _ = pca_axis(centre0)
        for g in range(7):
            T = Tss[g][k].float().cpu()
            np.save(f'{od}/Ts_{g}_{k:02d}.npy', T.numpy())
            img = imgss[g][k][:, 0].cpu()
            if c['resize']:
                img = F.interpolate(img[:, None].float(), size=c['resize'], mode='bilinear')[:, 0].round().clamp(0, 255).to(torch.uint8)
            np.save(f'{od}/imgs_{g}_{k:02d}.npy', img.numpy())
            if segss is not None:
                np.save(f'{od}/segs_{g}_{k:02d}.npy', segss[g][k][:, 0].cpu().to(torch.uint8).numpy())
            a, n, _ = frames_axes(T.numpy(), c['H'], c['W'], c['spacing'])
            yaws[f'abs_{g}_{k:02d}'] = torch.rad2deg(matrix_to_euler_angles((T @ Tc)[:, :3, :3], 'ZYX').flip(-1))[:, 0].numpy().astype(np.float32)
            yaws[f'rel_{g}_{k:02d}'] = yaw_deg(a, n, f).astype(np.float32)
        print(ds, k, flush=True)
    np.savez(f'{od}/yaw.npz', **yaws)
    json.dump(dict(groups=GROUPS, n_sweeps=n_sweeps, subject_of_sweep=[c['subject'](k) for k in range(n_sweeps)],
                   real_groups=c['real_groups'], resize=c['resize']), open(f'{od}/meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
