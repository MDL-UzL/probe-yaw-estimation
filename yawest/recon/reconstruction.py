"""Differentiable voxelisation of tracked 2D frames (inverse grid sampling) and extraction of arbitrary planes."""
import torch
import torch.nn.functional as F
from kornia.geometry.bbox import bbox_generator3d
from torch.autograd import Function
from torch.autograd.functional import jacobian

from .transforms import normalise_transform, transform_points


class InverseGridSampler(Function):
    """Adjoint of grid_sample: splats input values onto a regular grid at the sampling locations."""

    @staticmethod
    def forward(ctx, input, grid, shape, mode, padding_mode, align_corners):
        ctx.save_for_backward(input, grid)
        ctx.mode, ctx.padding_mode, ctx.align_corners = mode, padding_mode, align_corners
        zeros = torch.zeros(shape, dtype=input.dtype, device=input.device)
        return -jacobian(lambda x: (F.grid_sample(x, grid, mode, padding_mode, align_corners) - input).pow(2).mul(0.5).sum(), zeros)

    @staticmethod
    def backward(ctx, grad_output):
        input, grid = ctx.saved_tensors
        mode, padding_mode, align_corners = ctx.mode, ctx.padding_mode, ctx.align_corners
        B, C = input.shape[:2]
        input_shape = input.shape[2:]
        grad_output_shape = grad_output.shape[2:]
        y = jacobian(lambda x: F.grid_sample(grad_output.unsqueeze(2).view(B * C, 1, *grad_output_shape), x, mode, padding_mode, align_corners).mean(),
                     grid.unsqueeze(1).repeat(1, C, *([1] * (len(input_shape) + 1))).view(B * C, *input_shape, len(input_shape))
                     ).view(B, C, *input_shape, len(input_shape))
        grad_grid = (input.numel() * input.unsqueeze(-1) * y).sum(1)
        grad_input = F.grid_sample(grad_output, grid, mode, padding_mode, align_corners)
        return grad_input, grad_grid, None, None, None, None


def inverse_grid_sample(input, grid, shape, mode='bilinear', padding_mode='zeros', align_corners=True):
    return InverseGridSampler.apply(input, grid, shape, mode, padding_mode, align_corners)


def aabb_kpts(kpts, margin=(0, 0, 0)):
    T = torch.eye(4, device=kpts.device)
    lo, hi = kpts.min(0).values.floor(), kpts.max(0).values.ceil()
    T[:3, 3] = lo - torch.tensor(margin, device=kpts.device).float()
    shape = hi - lo + 2 * torch.tensor(margin, device=kpts.device).float()
    return T, shape


def get_reconstruction_volume(Ts, H, W, spacing, margin=(0, 0, 0)):
    """Axis-aligned bounding volume (pose T_rec, extent in mm) of all frames of size H x W at poses Ts."""
    bb = bbox_generator3d(torch.tensor([0]), torch.tensor([0]), torch.tensor([0]), torch.tensor([H]), torch.tensor([W]),
                          torch.tensor([0])).float().to(Ts.device).view(-1, 3) * spacing
    return aabb_kpts(transform_points(Ts, bb).view(-1, 3), margin=margin)


def reconstruct_imgs(Ts, imgs, shape, spacing=1, scale_in=1, scale_out=1, mode='bilinear', padding_mode='zeros',
                     align_corners=True, normalise=False):
    """Splat frames imgs [N, C, H, W, 1] at poses Ts [N, 4, 4] (relative to the volume) into a volume of extent shape."""
    B, C, D, H, _ = imgs.shape
    mode_ = 'trilinear' if mode == 'bilinear' else mode
    imgs_in = F.interpolate(imgs, scale_factor=[scale_in, scale_in, 1], mode=mode_, align_corners=align_corners if mode != 'nearest' else None)
    _, _, D_in, H_in, _ = imgs_in.shape
    shape_out = (shape / spacing * scale_out).round().long()
    Ts_ = Ts.clone()
    Ts_[:, :3, 3] /= spacing
    theta = normalise_transform(Ts_, shape / spacing, (D, H, 1))
    grid = F.affine_grid(theta[:, :3, :], (B, C, D_in, H_in, 1), align_corners).permute(3, 1, 2, 0, 4)
    if normalise:
        rec = inverse_grid_sample(torch.cat([imgs_in.permute(4, 1, 2, 3, 0), torch.ones(1, 1, D_in, H_in, B, device=imgs.device)], dim=1),
                                  grid, (1, C + 1, *shape_out), mode, padding_mode, align_corners)
        return rec[:, :-1] / (rec[:, -1:] + 1e-8)
    return inverse_grid_sample(imgs_in.permute(4, 1, 2, 3, 0), grid, (1, C, *shape_out), mode, padding_mode, align_corners)


def extract_imgs(Ts, rec, shape, spacing=1, scale_in=1, scale_out=1, mode='bilinear', padding_mode='zeros', align_corners=True):
    """Sample planes of size shape (H, W) at poses Ts (relative to the volume) from volume rec [1, C, D, H, W]."""
    rec = rec.expand(Ts.shape[0], -1, -1, -1, -1)
    B, C, D, H, W = rec.shape
    mode_ = 'trilinear' if mode == 'bilinear' else mode
    shape_in = (shape * scale_in).round().long()
    shape_out = (shape * scale_out).round().long()
    Ts_ = Ts.clone()
    Ts_[:, :3, 3] /= spacing
    theta = normalise_transform(Ts_, (D / scale_in, H / scale_in, W / scale_in), (*shape.tolist(), 1))
    grid = F.affine_grid(theta[:, :3, :], (B, C, shape_in[0].item(), shape_in[1].item(), 1), align_corners)
    imgs = F.grid_sample(rec, grid, mode, padding_mode, align_corners)
    return F.interpolate(imgs, (*shape_out.tolist(), 1), mode=mode_, align_corners=align_corners)
