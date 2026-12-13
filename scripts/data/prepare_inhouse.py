"""In-house forearm data: 7 rotation groups per subject -> DATA_ROOT/inhouse/data_rotation.pth

Per subject, the three tracked sweeps (straight 'pm0', 'p45', 'm45') are cropped to their common extent along the arm
and resampled to 200 frames. Rotations of +-22.5 and +-67.5 deg are simulated by reconstructing the straight sweep and
re-slicing it with poses rotated about the image centre line. Group order: [-67.5, -45, -22.5, 0, 22.5, 45, 67.5]
(the +-45 groups are the real acquisitions).
Input: DATA_ROOT/inhouse/raw/<subject>/LH_{pm0,p45,m45}_L_top.h5 with datasets Ts, imgs, metadata/{shape, spacing}.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import h5py  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config  # noqa: E402
from yawest.recon import extract_imgs, get_reconstruction_volume, interpolate_transforms, random_rigid_transforms, reconstruct_imgs  # noqa: E402

FILES = ['LH_pm0_L_top.h5', 'LH_p45_L_top.h5', 'LH_m45_L_top.h5']


def load(path, device):
    with h5py.File(path, 'r') as h:
        return (torch.tensor(h['Ts'][:], device=device), torch.tensor(h['imgs'][:], device=device)[:, None],
                h['metadata/shape'][0].tolist(), h['metadata/spacing'][0].tolist())


def resample(Ts, imgs, H, W, n=200):
    Ts = interpolate_transforms(torch.linspace(0, 1, n, device=Ts.device), torch.linspace(0, 1, Ts.shape[0], device=Ts.device), Ts)
    imgs = F.interpolate(imgs.unsqueeze(4).permute(4, 1, 2, 3, 0).float(), [H, W, n], mode='trilinear').permute(4, 1, 2, 3, 0)[..., 0]
    return Ts, imgs


def main(device='cuda'):
    subjects = sorted(os.path.basename(d) for d in glob.glob(f'{config.INHOUSE_RAW_DIR}/*') if os.path.isdir(d))
    groups = {g: ([], []) for g in [-67.5, -45, -22.5, 0, 22.5, 45, 67.5]}
    for subj in subjects:
        zmin, zmax = [], []
        for f in FILES:
            Ts, _, (H, W), sp = load(f'{config.INHOUSE_RAW_DIR}/{subj}/{f}', device)
            Tc = torch.eye(4, device=device)
            Tc[1, 3] = W * sp[1] / 2
            z = (Ts @ Tc)[:, 2, 3]
            zmin.append(z.min().item())
            zmax.append(z.max().item())
        lo, hi = max(zmin), min(zmax)
        for f, g in zip(FILES, [0, 45, -45]):
            Ts, imgs, (H, W), sp = load(f'{config.INHOUSE_RAW_DIR}/{subj}/{f}', device)
            sp = sp[0]
            Tc = torch.eye(4, device=device)
            Tc[1, 3] = W * sp / 2
            z = (Ts @ Tc)[:, 2, 3]
            m = (z > lo) & (z < hi)
            Ts, imgs = Ts[m], imgs[m]
            if g == 0:
                T_rec, shape_rec = get_reconstruction_volume(Ts, H, W, sp)
                Ti = interpolate_transforms(torch.linspace(0, 1, 3000, device=device), torch.linspace(0, 1, Ts.shape[0], device=device), Ts)
                ii = F.interpolate(imgs.unsqueeze(4).permute(4, 1, 2, 3, 0).float(), [H, W, 3000], mode='trilinear').permute(4, 1, 2, 3, 0)[..., 0]
                rec = reconstruct_imgs(T_rec.inverse() @ Ti, ii.unsqueeze(4), shape_rec, sp, scale_in=0.5, scale_out=0.5, normalise=True)
            Ts, imgs = resample(Ts, imgs, H, W)
            groups[g][0].append(Ts.cpu())
            groups[g][1].append(imgs.to(torch.uint8).cpu())
            if g == 0:
                for gs in [-67.5, -22.5, 22.5, 67.5]:
                    Tr = Ts @ Tc @ random_rigid_transforms(1, [(gs, gs), 0, 0], [0, 0, 0]).to(device) @ Tc.inverse()
                    im = extract_imgs(T_rec.inverse() @ Tr, rec, torch.tensor([H, W]).float(), sp, scale_in=0.5)[..., 0]
                    groups[gs][0].append(Tr.cpu())
                    groups[gs][1].append(im.to(torch.uint8).cpu())
                del rec
        print(subj, flush=True)
    order = [-67.5, -45, -22.5, 0, 22.5, 45, 67.5]
    torch.save([[groups[g][0] for g in order], [groups[g][1] for g in order]], config.INHOUSE_ROT)


if __name__ == '__main__':
    main()
