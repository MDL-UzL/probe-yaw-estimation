"""TUS-REC2024 geometry: calibration, scan listing, image crop and on-the-fly re-slicing of reconstructed volumes.

Image pixels (x = column/lateral, y = row/axial) -> mm via S_PX2MM -> camera via T_mm = tforms @ T_TOOL_IMG.
Volumes are stored in a motion-aligned frame (rows of B: x depth, y lateral, z sweep direction) with origin `top`
(mean probe position); voxel index = (q - lo) / VOX.
"""
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

import config
from .yaw import fold90

H, W = 480, 640
VOX = 0.5                                                 # mm
ROW0, ROW1, COL0, COL1, STRIDE = 36, 300, 160, 480, 2     # crop: 8-66 mm depth, +-35 mm lateral
CROP_H, CROP_W = (ROW1 - ROW0) // STRIDE, (COL1 - COL0) // STRIDE   # 132 x 160
REC_ROWS = 320                                            # volumes up to ~70 mm depth


def load_calib(path):
    rows = [r for r in csv.reader(open(path))]
    S = np.array([[float(v) for v in r] for r in rows[1:5]])
    T = np.array([[float(v) for v in r] for r in rows[6:10]])
    return S, T


_calib = os.path.join(config.TUSREC_DIR, 'calib_matrix.csv')
S_PX2MM, T_TOOL_IMG = load_calib(_calib) if os.path.exists(_calib) else (np.eye(4), np.eye(4))
SX, SY = S_PX2MM[0, 0], S_PX2MM[1, 1]


def scan_files():
    """(subject, scan_name, frames_path, tforms_path, split) for all scans (train parts 1/2 and official validation)."""
    D = config.TUSREC_DIR
    out = []
    for part in ['train_part1', 'train_part2']:
        for subj in sorted(os.listdir(f'{D}/{part}')):
            d = f'{D}/{part}/{subj}'
            if os.path.isdir(d):
                out += [(subj, f[:-3], f'{d}/{f}', f'{d}/{f}', 'train') for f in sorted(os.listdir(d)) if f.endswith('.h5')]
    for subj in sorted(os.listdir(f'{D}/val/frames')):
        for f in sorted(os.listdir(f'{D}/val/frames/{subj}')):
            if f.endswith('.h5'):
                out.append((subj, f[:-3], f'{D}/val/frames/{subj}/{f}', f'{D}/val/transfs/{subj}/{f}', 'val'))
    return out


def local_frames(tforms):
    """tforms [N, 4, 4] -> image centre (mm) [N, 3], unit axes a (axial), l (lateral), n (normal), max |a . l|."""
    T = tforms.astype(np.float64) @ T_TOOL_IMG @ S_PX2MM
    R = T[:, :3, :3]
    l = R[:, :, 0] / np.linalg.norm(R[:, :, 0], axis=1, keepdims=True)
    a = R[:, :, 1] / np.linalg.norm(R[:, :, 1], axis=1, keepdims=True)
    n = np.cross(a, l)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    centre = (T @ np.array([W / 2, H / 2, 0, 1.0]))[:, :3]
    return centre, a, l, n, np.abs(np.einsum('ij,ij->i', a, l)).max()


def crop(frames):
    return frames[..., ROW0:ROW1:STRIDE, COL0:COL1:STRIDE]


def tforms_to_mm(tforms):
    return tforms.astype(np.float64) @ T_TOOL_IMG


def rot_axial(theta_deg, device='cpu'):
    """[K, 4, 4] rotation about the axial axis through the top centre of the image (mm image frame).

    Local axes: u lateral, v axial, w = u x v. With n = a x l = -w, +theta turns the lateral axis towards n.
    """
    t = torch.deg2rad(torch.as_tensor(theta_deg, dtype=torch.float64, device=device)).view(-1)
    c, s = torch.cos(t), torch.sin(t)
    R = torch.eye(4, dtype=torch.float64, device=device).repeat(t.shape[0], 1, 1)
    R[:, 0, 0], R[:, 2, 0] = c, -s
    R[:, 0, 2], R[:, 2, 2] = s, c
    Tc = torch.eye(4, dtype=torch.float64, device=device)
    Tc[0, 3] = W / 2 * SX
    return Tc @ R @ torch.linalg.inv(Tc)


def crop_pixels_mm(device='cpu'):
    ys, xs = torch.meshgrid(torch.arange(ROW0, ROW1, STRIDE, dtype=torch.float64, device=device),
                            torch.arange(COL0, COL1, STRIDE, dtype=torch.float64, device=device), indexing='ij')
    return torch.stack([xs * SX, ys * SY, torch.zeros_like(xs), torch.ones_like(xs)]).view(4, -1)


def fill_holes(vol):
    """Fill isolated empty voxels (0) inside the sweep from their 3x3x3 neighbourhood."""
    v, c = vol.float(), (vol > 0).float()
    k = torch.ones(1, 1, 3, 3, 3, device=vol.device)
    num, den = F.conv3d(v, k, padding=1), F.conv3d(c, k, padding=1)
    return torch.where((c == 0) & (den >= 6), (num / den.clamp(min=1)).round().clamp(1, 255), v).to(torch.uint8)


class VolumeSampler:
    """Reconstructed volume of a straight sweep on the GPU; samples rotated crops at the tracked frame poses."""

    def __init__(self, d, device):
        self.vol = fill_holes(torch.as_tensor(d['vol'], device=device)[None, None])
        self.lo = torch.as_tensor(d['lo'], dtype=torch.float64, device=device)
        self.B = torch.as_tensor(d['B'], dtype=torch.float64, device=device)
        self.top = torch.as_tensor(d['top'], dtype=torch.float64, device=device)
        self.T_mm = torch.as_tensor(d['T_mm'], dtype=torch.float64, device=device)
        self.base_yaw = torch.as_tensor(d['base_yaw'], dtype=torch.float32, device=device)
        self.size = torch.tensor(self.vol.shape[2:], dtype=torch.float64, device=device)
        self.pix = crop_pixels_mm(device)
        self.n = self.T_mm.shape[0]

    def slice(self, idx, theta_deg):
        """Frame indices idx [K], rotations theta [K] (deg) -> crops [K, CROP_H, CROP_W] (0..255), coverage [K, ...]."""
        T = self.T_mm[idx] @ rot_axial(theta_deg, self.vol.device)
        p = (T @ self.pix)[:, :3].transpose(1, 2) - self.top
        q = (p @ self.B.T - self.lo) / VOX
        g = (2 * q / (self.size - 1) - 1).flip(-1).view(1, len(idx), CROP_H, CROP_W, 3).half()
        vol = self.vol.half()
        img = F.grid_sample(vol, g, mode='bilinear', align_corners=True)[0, 0]
        cov = F.grid_sample((vol > 0).half(), g, mode='bilinear', align_corners=True)[0, 0]
        return img, cov


def yaw_from_T_mm(T_mm, f):
    """Yaw [N] for poses in the mm image frame (columns u, v, w) w.r.t. axis f (camera coordinates)."""
    R = T_mm[:, :3, :3]
    l = R[:, :, 0] / np.linalg.norm(R[:, :, 0], axis=1, keepdims=True)
    a = R[:, :, 1] / np.linalg.norm(R[:, :, 1], axis=1, keepdims=True)
    n = np.cross(a, l)
    fp = f[None] - np.einsum('ij,j->i', a, f)[:, None] * a
    fp /= np.linalg.norm(fp, axis=1, keepdims=True)
    return fold90(np.degrees(np.arctan2(np.einsum('ij,ij->i', a, np.cross(fp, n)), np.einsum('ij,ij->i', n, fp))))
