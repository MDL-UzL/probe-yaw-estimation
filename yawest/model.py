"""Yaw estimation network, prediction heads, input pre-processing and augmentation."""
import torch
import torch.nn.functional as F
from monai.networks.nets import AutoEncoder


class Net(torch.nn.Module):
    """3D convolutional encoder (encoder of a MONAI AutoEncoder) with two output variants.

    head='pool': global average pooling of the last feature map (128 outputs). Note that the last encoder block ends
                 with an instance normalisation, which makes globally pooled features nearly input-independent.
    head='flat': flattened last feature map followed by a fully connected layer (128 outputs).
    """

    def __init__(self, head='pool'):
        super().__init__()
        self.enc = AutoEncoder(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128),
                               strides=(2, 2, 2, 2)).encode
        self.head = head
        self.fc = torch.nn.LazyLinear(128) if head == 'flat' else torch.nn.Identity()

    def forward(self, x):
        f = self.enc(x)
        if self.head == 'flat':
            return self.fc(f.flatten(1))
        return F.adaptive_avg_pool3d(f, 1).flatten(1)


def build_model(device, head='pool', input_shape=None):
    """Create the network; input_shape (T, H, W) is required for head='flat' to initialise the lazy layer."""
    model = Net(head).to(device)
    if input_shape is not None:
        model(torch.zeros(1, 1, *input_shape, device=device))
    return model


class Head:
    """heat: softmax over 128 bins in [-90, 90] -> expected angle, MSE loss.
    cls:  n_cls signed bins in [-90, 90], cross-entropy, prediction = centre of the most likely bin.
    direct: first output = angle / 90, MSE loss."""

    def __init__(self, method, device, n_cls=16):
        self.method, self.n_cls = method, n_cls
        if method == 'heat':
            self.bins = torch.linspace(-90, 90, 128, device=device)
        elif method == 'cls':
            self.edges = torch.linspace(-90, 90, n_cls + 1, device=device)
            self.centres = (self.edges[:-1] + self.edges[1:]) / 2

    def loss(self, feat, target):
        if self.method == 'heat':
            return F.mse_loss(self.predict(feat), target)
        if self.method == 'cls':
            return F.cross_entropy(feat[:, :self.n_cls], torch.bucketize(target.clamp(-89.999, 89.999), self.edges[1:-1]))
        return F.mse_loss(feat[:, 0], target / 90)

    def predict(self, feat):
        if self.method == 'heat':
            return (F.softmax(feat[:, :128].float(), 1) * self.bins).sum(1)
        if self.method == 'cls':
            return self.centres[feat[:, :self.n_cls].argmax(1)]
        return feat[:, 0].float() * 90


_GAUSS = {}


def prep(x):
    """Network input [B, 1, T, H, W] in [0, 1]: Gaussian smoothing (sigma = 1 px) per frame, applied identically to
    real and simulated frames to reduce the sharpness difference between acquired and re-sliced images."""
    if x.device not in _GAUSS:
        r = torch.arange(-2, 3, dtype=torch.float32, device=x.device)
        g = torch.exp(-r ** 2 / 2)
        g = g / g.sum()
        _GAUSS[x.device] = (g.view(1, 1, 1, 5, 1), g.view(1, 1, 1, 1, 5))
    gy, gx = _GAUSS[x.device]
    x = F.conv3d(x, gy.to(x.dtype), padding=(0, 2, 0))
    return F.conv3d(x, gx.to(x.dtype), padding=(0, 0, 2))


def augment(x, rng):
    """Optional training augmentation per window: gain U(0.7, 1.3), gamma U(0.7, 1.5), multiplicative speckle noise."""
    B = x.shape[0]
    r = lambda lo, hi: torch.tensor(rng.uniform(lo, hi, B), device=x.device, dtype=x.dtype).view(B, 1, 1, 1, 1)  # noqa: E731
    x = (x.clamp(min=0) ** r(0.7, 1.5)) * r(0.7, 1.3)
    return (x * (1 + r(0.0, 0.25) * torch.randn_like(x))).clamp(0, 1)


def write_csv(path, header, rows):
    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in rows:
            f.write(','.join(str(x) for x in r) + '\n')
