"""Rotation correction by reconstruction and re-slicing (in-house forearm and SegThy) and its evaluation helpers.

Poses follow the convention of the rotation datasets: local x = axial (image rows), y = lateral (columns), z = normal;
rotations about the axial axis pass through the image centre line (T_center).
"""
import glob
import os

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.networks.nets import SegResNet
from skimage.morphology import convex_hull_image

import config
from .recon import extract_imgs, get_reconstruction_volume, interpolate_transforms, reconstruct_imgs

# SegThy: 200 x 300 px at 1 voxel; forearm: half resolution (400 x 305 px, 0.125 mm) to fit into GPU memory
GEOM = {'segthy': dict(H=200, W=300, sp=1.0, n_inter=1000, scale=1.0),
        'arm': dict(H=400, W=305, sp=2 * 0.062466248869895935, n_inter=2000, scale=1.0)}
SMOOTH = 15        # predictions used for correction: causal mean of the last 15 per-frame predictions


def rot_x(deg, device):
    t = torch.deg2rad(torch.as_tensor(deg, dtype=torch.float32, device=device)).view(-1)
    R = torch.eye(4, device=device).repeat(len(t), 1, 1)
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = torch.cos(t), -torch.sin(t), torch.sin(t), torch.cos(t)
    return R


def rotate_poses(T, delta_deg, W, sp):
    """Rotate poses about the axial axis through the image centre line: T . Tc . Rx(delta) . Tc^-1."""
    Tc = torch.eye(4, device=T.device)
    Tc[1, 3] = W * sp / 2
    return T @ Tc @ rot_x(delta_deg, T.device) @ torch.linalg.inv(Tc)


def valid2d(x):
    """Valid pixels per frame: convex hull of the non-zero pixels. Anechoic regions with intensity 0 (vessel lumina)
    count as valid; zero regions outside the source volume or the reconstructed plane lie outside the hull."""
    m = (x > 0).cpu().numpy()
    out = np.zeros_like(m)
    for i, f in enumerate(m):
        if f.sum() > 10:
            out[i] = convex_hull_image(f)
    return torch.tensor(out, device=x.device)


def reconstruct(T, imgs, g, valid=None):
    """Voxelise frames imgs [N, H, W] at poses T [N, 4, 4] with dense intermediate poses; invalid pixels (outside the
    field of view or source volume) do not contribute. Splatting is additive and therefore done in blocks.
    Returns the volume, its pose and the coverage volume (1 where at least one valid pixel contributed)."""
    H, W, sp, n, s = g['H'], g['W'], g['sp'], g['n_inter'], g['scale']
    T_rec, shape_rec = get_reconstruction_volume(T, H, W, sp)
    Ti = T_rec.inverse() @ interpolate_transforms(torch.linspace(0, 1, n, device=T.device), torch.linspace(0, 1, T.shape[0], device=T.device), T)
    ii = F.interpolate(imgs[None, None].permute(0, 1, 3, 4, 2).float(), [H, W, n], mode='trilinear').permute(4, 1, 2, 3, 0)[..., 0].unsqueeze(4)
    v = valid2d(imgs) if valid is None else valid
    valid = (F.interpolate(v[None, None].permute(0, 1, 3, 4, 2).float(), [H, W, n], mode='trilinear') > 0.999)
    valid = valid.permute(4, 1, 2, 3, 0)[..., 0].unsqueeze(4).float()
    ii.mul_(valid)
    num = den = 0
    for c in range(0, n, 400):
        num = num + reconstruct_imgs(Ti[c:c + 400], ii[c:c + 400], shape_rec, sp, scale_in=s, scale_out=s, normalise=False)
        den = den + reconstruct_imgs(Ti[c:c + 400], valid[c:c + 400], shape_rec, sp, scale_in=s, scale_out=s, normalise=False)
    del ii, valid
    rec = torch.where(den > 1e-3, num / den.clamp(min=1e-3), torch.zeros_like(num))
    return rec, T_rec, (den > 1e-3).float()


def reslice(rec, T_rec, T, g):
    return extract_imgs(T_rec.inverse() @ T, rec, torch.tensor([g['H'], g['W']]).float(), g['sp'], scale_in=g['scale'])[..., 0][:, 0]


def load_preds(run_prefix, fold):
    """Per (sweep, group): frames and causally smoothed predictions of the angle-estimation run of this fold."""
    df = pd.read_csv(f'{config.OLD_WORK}/runs/{run_prefix}_f{fold}/pred_test.csv')
    out = {}
    for (k, gr), d in df.groupby(['sweep', 'group']):
        d = d.sort_values('frame')
        out[(int(k), int(gr))] = (d.frame.to_numpy(), pd.Series(d.pred.to_numpy()).rolling(SMOOTH, min_periods=1).mean().to_numpy())
    return out


def masked_ssim(X, Y, mask, data_range=255.0):
    """SSIM (Gaussian window 11, sigma 1.5) of X and Y [N, 1, H, W], averaged over the (border-cropped) mask."""
    c = torch.arange(11, dtype=torch.float, device=X.device) - 5
    w = torch.exp(-c ** 2 / (2 * 1.5 ** 2))
    w = (w / w.sum()).view(1, 1, -1)

    def blur(t):
        return F.conv2d(F.conv2d(t, w.view(1, 1, 1, -1)), w.view(1, 1, -1, 1))
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu1, mu2 = blur(X), blur(Y)
    s1, s2, s12 = blur(X * X) - mu1 ** 2, blur(Y * Y) - mu2 ** 2, blur(X * Y) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + C1) / (mu1 ** 2 + mu2 ** 2 + C1)) * ((2 * s12 + C2) / (s1 + s2 + C2))
    return ssim_map[mask[..., 5:-5, 5:-5]].mean().item()


# --- SegThy volumes and segmentation model ---
SEG_H, SEG_W = 200, 300


def segthy_volume_files():
    """Index k of the sweeps = aligned volumes sorted by file name (training subjects precede the test subjects)."""
    us = sorted(glob.glob(f'{config.SEGTHY_ALIGNED_DIR}/*_US/*_US_aligned.nii.gz'), key=os.path.basename)
    return us, [p.replace('_US/', '_label/').replace('_US_aligned', '_aligned') for p in us]


def load_vol(path, device):
    return torch.from_numpy(nib.load(path).get_fdata()).float().to(device)[None, None]


def slice_vol(T, vol, nearest=False):
    kw = dict(mode='nearest', align_corners=None) if nearest else {}
    return extract_imgs(T, vol, torch.tensor([SEG_H, SEG_W]).float(), 1, **kw)[..., 0][:, 0]


def zero_poses(k, device):
    """Exact 0 deg planes: poses of the 0 deg group with the residual random offset rotated out."""
    T = torch.tensor(np.load(f'{config.OLD_WORK}/cache/segthy/Ts_3_{k:02d}.npy'), device=device)
    yaw = torch.tensor(np.load(f'{config.OLD_WORK}/cache/segthy/yaw.npz')[f'abs_3_{k:02d}'], device=device)
    return rotate_poses(T, -yaw, SEG_W, 1.0)


def pad(x):
    return F.pad(x, (10, 10, 12, 12))


def unpad(x):
    return x[..., 12:-12, 10:-10]


def make_seg_model(device):
    return SegResNet(spatial_dims=2, in_channels=1, out_channels=4, init_filters=32).to(device)
