import torch
from pytorch3d.transforms import se3_log_map, se3_exp_map, euler_angles_to_matrix


def homogeneous(kpts):
    return torch.cat([kpts, torch.ones(*kpts.shape[:-1], 1, device=kpts.device)], dim=-1)


def transform_points(Ts, kpts):
    return (Ts @ homogeneous(kpts).transpose(-1, -2)).transpose(-1, -2)[..., :-1].contiguous()


def interpolate_transforms(x, xp, fp):
    """Interpolate rigid transforms fp given at positions xp to positions x (geodesic in SE(3))."""
    dist0 = x.view(-1, 1) - xp.view(1, -1)
    dist0[dist0 < 0] = torch.finfo(dist0.dtype).max
    _, inds0 = torch.topk(-dist0, k=1)
    dist1 = -x.view(-1, 1) + xp.view(1, -1)
    dist1[dist1 < 0] = torch.finfo(dist1.dtype).max
    _, inds1 = torch.topk(-dist1, k=1)
    inds = torch.cat([inds0, inds1], dim=1)
    t = (torch.diff(torch.stack([xp[inds][:, 0], x], dim=1), dim=1)[:, 0] / (torch.diff(xp[inds], dim=1)[:, 0] + 1e-8)).float()
    fp_01 = fp[inds[:, 1]] @ fp[inds[:, 0]].inverse()
    fp_01[:, 3, :3] = 0
    return se3_exp_map(t.view(-1, 1) * se3_log_map(fp_01.permute(0, 2, 1))).permute(0, 2, 1) @ fp[inds[:, 0]]


def normal_transform_pixel(D, H, W, eps=1e-6, device=None, dtype=None):
    tr_mat = torch.tensor([[0.0, 0.0, 1.0, -1.0],
                           [0.0, 1.0, 0.0, -1.0],
                           [1.0, 0.0, 0.0, -1.0],
                           [0.0, 0.0, 0.0, 1.0]], device=device, dtype=dtype)
    tr_mat[2, 0] = tr_mat[2, 0] * 2.0 / (eps if D == 1 else D - 1.0)
    tr_mat[1, 1] = tr_mat[1, 1] * 2.0 / (eps if H == 1 else H - 1.0)
    tr_mat[0, 2] = tr_mat[0, 2] * 2.0 / (eps if W == 1 else W - 1.0)
    return tr_mat.unsqueeze(0)


def normalise_transform(T, shape_in, shape_out):
    """Map a voxel-space transform to the normalised [-1, 1] coordinates used by affine_grid/grid_sample."""
    T_in = normal_transform_pixel(*shape_in, device=T.device, dtype=T.dtype)
    T_out = normal_transform_pixel(*shape_out, device=T.device, dtype=T.dtype).inverse()
    return T_in @ T @ T_out


def random_rigid_transforms(batch_size, euler_limits, translation_limits, degrees=True):
    """Random rigid transforms with Euler angles (XYZ) and translations drawn uniformly from the given limits."""
    def parse(limits):
        return (-limits, limits) if isinstance(limits, (int, float)) else limits
    euler_limits = tuple(map(parse, euler_limits))
    translation_limits = tuple(map(parse, translation_limits))
    angles = torch.stack([torch.empty(batch_size).uniform_(*lim) for lim in euler_limits], dim=1)
    R = euler_angles_to_matrix(torch.deg2rad(angles) if degrees else angles, convention='XYZ')
    t = torch.stack([torch.empty(batch_size).uniform_(*lim) for lim in translation_limits], dim=1)
    T = torch.eye(4).repeat(batch_size, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T
