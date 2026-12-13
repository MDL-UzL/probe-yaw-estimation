"""SegThy: straight 200-frame sweeps with simulated yaw -> DATA_ROOT/segthy/data_rotation_segthy.pth

For each aligned volume (sorted by file name), a straight sweep of 200 frames (200 x 300 px) is extracted at yaw
rotations of 0, +-22.5, +-45 and +-67.5 deg, each with a uniform random offset of +-10 deg (about the image centre
line). Images and label maps are stored; group order [-67.5, -45, -22.5, 0, 22.5, 45, 67.5].
Input: DATA_ROOT/segthy/aligned/{train,test}_US/*_US_aligned.nii.gz and {train,test}_label/*_aligned.nii.gz.
The volumes are spatially aligned with the acquisition axis beforehand (not part of this repository).
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import nibabel as nib  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
from yawest.recon import extract_imgs, random_rigid_transforms  # noqa: E402

H, W = 200, 300
GROUPS = [-67.5, -45, -22.5, 0, 22.5, 45, 67.5]


def volume_files():
    us = sorted(glob.glob(f'{config.SEGTHY_ALIGNED_DIR}/*_US/*_US_aligned.nii.gz'), key=os.path.basename)
    return us, [p.replace('_US/', '_label/').replace('_US_aligned', '_aligned') for p in us]


def straight_poses(device):
    Ts = torch.eye(4, device=device)
    Ts[:3, 3] = torch.tensor([350, 500, 600.]) / 2
    Ts[0, 3] -= 100
    Ts = Ts.repeat(200, 1, 1)
    Ts[:, 2, 3] += torch.linspace(-100, 100, 200, device=device)
    Tc = torch.eye(4, device=device)
    Tc[1, 3] = W / 2
    return Ts @ Tc.inverse(), Tc


def main(device='cuda', seed=0):
    torch.manual_seed(seed)
    Ts, Tc = straight_poses(device)
    out = {g: ([], [], []) for g in GROUPS}
    for us, lab in zip(*volume_files()):
        img = torch.from_numpy(nib.load(us).get_fdata()).float().to(device)[None, None]
        seg = torch.from_numpy(nib.load(lab).get_fdata()).float().to(device)[None, None]
        for g in GROUPS:
            Tr = Ts @ Tc @ random_rigid_transforms(1, [(g - 10, g + 10), 0, 0], [0, 0, 0]).to(device) @ Tc.inverse()
            out[g][0].append(Tr.cpu())
            out[g][1].append(extract_imgs(Tr, img, torch.tensor([H, W]).float(), 1)[..., 0].to(torch.uint8).cpu())
            out[g][2].append(extract_imgs(Tr, seg, torch.tensor([H, W]).float(), 1, mode='nearest', align_corners=None)[..., 0].to(torch.uint8).cpu())
        print(os.path.basename(us), flush=True)
    torch.save([[out[g][i] for g in GROUPS] for i in range(3)], config.SEGTHY_ROT)


if __name__ == '__main__':
    main()
