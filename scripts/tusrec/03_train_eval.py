"""TUS-REC2024: training and test of one configuration (method x window x fold).

Training samples are causal (or centred) 20-frame windows. Simulated samples: a target yaw is drawn uniformly from
[-67.5, 67.5] deg, then a straight perpendicular sweep and frame are drawn until the rotated crop window is covered by
the reconstruction to >= 97 % (drawing the angle first keeps the label distribution uniform). With --real_frac, a
fraction of each batch consists of real perpendicular sweeps (straight, C, S) of the training subjects with their
ground-truth yaw.
Split: subjects 000-049 in 5 folds (seed 0); 5 subjects of the training part are an inner validation set used for
checkpoint selection on real sweeps. Subjects 050-052 (official validation set) are an additional hold-out set.
Outputs in WORK_DIR/tusrec/runs/<name>/: config.json, train_log.csv, best.pt, pred_real.csv, pred_holdout.csv,
pred_sim.csv, runtime.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
from yawest.model import Head, augment, build_model, prep, write_csv  # noqa: E402
from yawest.tusrec import CROP_H, CROP_W, VolumeSampler  # noqa: E402
from yawest.yaw import fold90  # noqa: E402

OUT = config.TUS_WORK
CACHE = f'{OUT}/cache'
SEQ = 20
SIM_TARGETS = [-67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5]
MIN_COV = 0.97
STRAIGHT = ['LH_Per_L_DtP', 'LH_Per_L_PtD', 'RH_Per_L_DtP', 'RH_Per_L_PtD']


def split(fold, seed=0):
    perm = np.random.RandomState(seed).permutation([f'{i:03d}' for i in range(50)])
    folds = [sorted(perm[k::5]) for k in range(5)]
    test = folds[fold]
    rest = sorted(s for k, f in enumerate(folds) if k != fold for s in f)
    val = sorted(np.random.RandomState(seed + 100 + fold).choice(rest, 5, replace=False))
    return [s for s in rest if s not in val], val, test


def offsets(window):
    """Frames before and after the labelled frame."""
    return (SEQ - 1, 0) if window == 'causal' else (SEQ // 2 - 1, SEQ // 2)


class Sim:
    """Simulated rotations from the reconstructed straight perpendicular sweeps of a list of subjects."""

    def __init__(self, subjects, device, fan):
        self.vs = [VolumeSampler(torch.load(f'{CACHE}/vol/{s}_{scan}.pt', weights_only=False), device)
                   for s in subjects for scan in STRAIGHT]
        self.fan, self.device = fan, device

    def window(self, v, j, theta, left, right):
        idx = torch.arange(j - left, j + right + 1, device=self.device)
        img, cov = v.slice(idx, torch.full((len(idx),), float(theta)))
        fan = self.fan.float()                    # sums in fp32 (fp16 overflows for large windows)
        return img * self.fan, ((cov.float() * fan).sum() / (fan.sum() * len(idx))).item()

    def batch(self, bs, left, right, rng):
        xs, ys = [], []
        while len(xs) < bs:
            t = rng.uniform(-67.5, 67.5)
            for _ in range(60):
                v = self.vs[rng.randint(len(self.vs))]
                j = rng.randint(left, v.n - right)
                img, c = self.window(v, j, t - v.base_yaw[j].item(), left, right)
                if c >= MIN_COV:
                    xs.append(img)
                    ys.append(t)
                    break
        return prep(torch.stack(xs)[:, None].float() / 255), torch.tensor(ys, device=self.device, dtype=torch.float32)


def real_scans(subjects):
    gt = np.load(f'{CACHE}/gt_yaw.npz')
    for s in subjects:
        for arm in ['LH', 'RH']:
            for form in 'LCS':
                for d in ['DtP', 'PtD']:
                    scan = f'{arm}_Per_{form}_{d}'
                    yield s, scan, np.load(f'{CACHE}/frames/{s}_{scan}.npy', mmap_mode='r'), gt[f'{s}/{scan}']


class Real:
    """Real perpendicular sweeps of a list of subjects with their ground-truth yaw."""

    def __init__(self, subjects, device):
        self.sw = [(np.ascontiguousarray(fr), gt) for _, _, fr, gt in real_scans(subjects)]
        self.device = device

    def batch(self, n, left, right, rng):
        xs, ys = [], []
        for _ in range(n):
            fr, gt = self.sw[rng.randint(len(self.sw))]
            j = rng.randint(left, fr.shape[0] - right)
            xs.append(fr[j - left:j + right + 1])
            ys.append(gt[j])
        x = torch.tensor(np.stack(xs), device=self.device)[:, None].float() / 255
        return prep(x), torch.tensor(np.array(ys), device=self.device, dtype=torch.float32)


@torch.no_grad()
def predict_sweep(model, head, frames, left, right, device, step=1, chunk=48):
    js = np.arange(left, frames.shape[0] - right, step)
    vid = torch.tensor(np.asarray(frames), device=device)
    out = []
    for k in range(0, len(js), chunk):
        x = prep(torch.stack([vid[j - left:j + right + 1] for j in js[k:k + chunk]])[:, None].float() / 255)
        with torch.autocast('cuda', torch.float16):
            out.append(head.predict(model(x)).float().cpu())
    return js, torch.cat(out).numpy()


def eval_real(model, head, subjects, left, right, device, step=1):
    rows = []
    for s, scan, frames, gt in real_scans(subjects):
        js, p = predict_sweep(model, head, frames, left, right, device, step)
        rows += [(s, scan, int(j), float(gt[j]), float(pj)) for j, pj in zip(js, p)]
    return rows


@torch.no_grad()
def eval_sim(model, head, subjects, left, right, device, fan, step=5):
    sim = Sim(subjects, device, fan)
    names = [(s, sc) for s in subjects for sc in STRAIGHT]
    rows = []
    for v, (s, sc) in zip(sim.vs, names):
        base = v.base_yaw.median().item()
        for tgt in SIM_TARGETS:
            for j in range(left, v.n - right, step):
                img, c = sim.window(v, j, tgt - base, left, right)
                with torch.autocast('cuda', torch.float16):
                    p = head.predict(model(prep(img[None, None].float() / 255))).item()
                rows.append((s, sc, tgt, j, round(c, 4), fold90(v.base_yaw[j].item() + tgt - base), p))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['heat', 'cls', 'direct'], required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--window', choices=['causal', 'centered'], default='causal')
    ap.add_argument('--head', choices=['pool', 'flat'], default='pool')
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--real_frac', type=float, default=0.0, help='fraction of real sweeps per batch')
    ap.add_argument('--aug', action='store_true', help='intensity/speckle augmentation (not used for the paper)')
    ap.add_argument('--iters', type=int, default=5000)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    name = a.name or f'{a.method}_{a.window}_f{a.fold}'
    rd = f'{OUT}/runs/{name}'
    os.makedirs(rd, exist_ok=True)
    device = f'cuda:{a.gpu}'
    torch.manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    train, val, test = split(a.fold)
    cfg = dict(vars(a), name=name, train=train, val=val, test=test, holdout=['050', '051', '052'], seq=SEQ,
               crop=[CROP_H, CROP_W], min_cov=MIN_COV, gpu_name=torch.cuda.get_device_name(device))
    json.dump(cfg, open(f'{rd}/config.json', 'w'), indent=1)

    left, right = offsets(a.window)
    fan = torch.tensor(np.load(f'{CACHE}/fan_mask_crop.npy'), device=device).half()
    sim = Sim(train, device, fan)
    n_real = int(round(a.bs * a.real_frac))
    real = Real(train, device) if n_real > 0 else None
    model = build_model(device, a.head, (SEQ, CROP_H, CROP_W))
    head = Head(a.method, device)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[3000, 4500], gamma=0.1)
    scaler = torch.cuda.amp.GradScaler()
    log, best, t0 = [], (np.inf, -1), time.time()
    for it in range(1, a.iters + 1):
        model.train()
        parts = []
        if a.bs - n_real > 0:
            parts.append(sim.batch(a.bs - n_real, left, right, rng))
        if n_real > 0:
            parts.append(real.batch(n_real, left, right, rng))
        x, y = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        if a.aug:
            x = augment(x, rng)
        opt.zero_grad()
        with torch.autocast('cuda', torch.float16):
            loss = head.loss(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % a.val_every == 0 or it == a.iters:
            model.eval()
            rows = eval_real(model, head, val, left, right, device, step=10)
            mae = float(np.mean([abs(fold90(p - g)) for *_, g, p in rows]))
            log.append((it, round(loss.item(), 4), round(mae, 3), round(time.time() - t0, 1)))
            print(f'{name} it {it} loss {loss.item():.4f} val MAE {mae:.2f} ({time.time() - t0:.0f}s)', flush=True)
            if mae < best[0]:
                best = (mae, it)
                torch.save(model.state_dict(), f'{rd}/best.pt')
    write_csv(f'{rd}/train_log.csv', ['iter', 'loss', 'val_real_mae', 'sec'], log)
    cfg.update(best_iter=best[1], best_val_real_mae=best[0], train_sec=round(time.time() - t0, 1))
    json.dump(cfg, open(f'{rd}/config.json', 'w'), indent=1)

    model.load_state_dict(torch.load(f'{rd}/best.pt'))
    model.eval()
    hdr = ['subject', 'scan', 'frame', 'gt', 'pred']
    write_csv(f'{rd}/pred_real.csv', hdr, eval_real(model, head, test, left, right, device))
    write_csv(f'{rd}/pred_holdout.csv', hdr, eval_real(model, head, ['050', '051', '052'], left, right, device))
    write_csv(f'{rd}/pred_sim.csv', ['subject', 'scan', 'target', 'frame', 'coverage', 'gt', 'pred'],
              eval_sim(model, head, test, left, right, device, fan))

    x = torch.rand(1, 1, SEQ, CROP_H, CROP_W, device=device)
    with torch.no_grad(), torch.autocast('cuda', torch.float16):
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200):
            head.predict(model(x))
        torch.cuda.synchronize()
    json.dump(dict(ms_per_window=(time.perf_counter() - t) / 200 * 1000, input=[1, 1, SEQ, CROP_H, CROP_W],
                   gpu=torch.cuda.get_device_name(device)), open(f'{rd}/runtime.json', 'w'))
    print(f'{name} done, best iteration {best[1]}, val MAE {best[0]:.2f}', flush=True)


if __name__ == '__main__':
    main()
