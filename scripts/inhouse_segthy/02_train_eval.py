"""In-house forearm ('arm') and SegThy: training and test of one configuration.

Subject-wise 5-fold cross-validation (seed 0); within the training subjects of a fold, 3 (forearm) or 2 (SegThy)
subjects form the inner validation set for checkpoint selection. All seven rotation groups are used for training.
Outputs in WORK_DIR/inhouse_segthy/runs/<name>/: config.json, train_log.csv, best.pt, pred_test.csv, runtime.json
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
from yawest.model import Head, build_model, prep, write_csv  # noqa: E402
from yawest.yaw import fold90  # noqa: E402

OUT = config.OLD_WORK


def split(n_subj, fold, n_val, seed=0):
    perm = np.random.RandomState(seed).permutation(n_subj)
    folds = [sorted(perm[k::5].tolist()) for k in range(5)]
    test = folds[fold]
    rest = sorted(s for k, f in enumerate(folds) if k != fold for s in f)
    val = sorted(np.random.RandomState(seed + 100 + fold).choice(rest, n_val, replace=False).tolist())
    return [s for s in rest if s not in val], val, test


class Data:
    """All rotation groups of a list of sweeps on the GPU with their per-frame ground-truth yaw."""

    def __init__(self, ds, sweeps, label, device):
        cd = f'{OUT}/cache/{ds}'
        yaw = np.load(f'{cd}/yaw.npz')
        self.items = [(k, g, torch.tensor(np.load(f'{cd}/imgs_{g}_{k:02d}.npy'), device=device), yaw[f'{label}_{g}_{k:02d}'])
                      for k in sweeps for g in range(7)]
        self.device = device

    def batch(self, bs, left, right, rng):
        xs, ys = [], []
        for _ in range(bs):
            k, g, img, y = self.items[rng.randint(len(self.items))]
            j = rng.randint(left, img.shape[0] - right)
            xs.append(img[j - left:j + right + 1])
            ys.append(y[j])
        return prep(torch.stack(xs)[:, None].float() / 255), torch.tensor(np.array(ys), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def predict(self, model, head, left, right, step=1, chunk=32):
        rows = []
        for k, g, img, y in self.items:
            js = np.arange(left, img.shape[0] - right, step)
            for c in range(0, len(js), chunk):
                jj = js[c:c + chunk]
                x = prep(torch.stack([img[j - left:j + right + 1] for j in jj])[:, None].float() / 255)
                with torch.autocast('cuda', torch.float16):
                    p = head.predict(model(x)).float().cpu().numpy()
                rows += [(k, g, int(j), float(y[j]), float(pj)) for j, pj in zip(jj, p)]
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', choices=['arm', 'segthy'], required=True)
    ap.add_argument('--method', choices=['heat', 'cls', 'direct'], required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--window', choices=['causal', 'centered'], default='causal')
    ap.add_argument('--head', choices=['pool', 'flat'], default='pool')
    ap.add_argument('--label', choices=['rel', 'abs'], default='rel')
    ap.add_argument('--seq', type=int, default=20, help='window length (frames)')
    ap.add_argument('--n_cls', type=int, default=16, help='number of bins for classification')
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--iters', type=int, default=5000)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    subj_of = json.load(open(f'{OUT}/cache/{a.ds}/meta.json'))['subject_of_sweep']
    train, val, test = split(max(subj_of) + 1, a.fold, 3 if a.ds == 'arm' else 2)
    sweeps = lambda subs: [k for k in range(len(subj_of)) if subj_of[k] in subs]  # noqa: E731
    name = a.name or f'{a.ds}_{a.method}_{a.window}_f{a.fold}'
    rd = f'{OUT}/runs/{name}'
    os.makedirs(rd, exist_ok=True)
    device = f'cuda:{a.gpu}'
    torch.manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    left, right = (a.seq - 1, 0) if a.window == 'causal' else (a.seq // 2 - 1, a.seq // 2)
    cfg = dict(vars(a), name=name, train_subjects=train, val_subjects=val, test_subjects=test,
               gpu_name=torch.cuda.get_device_name(device))
    json.dump(cfg, open(f'{rd}/config.json', 'w'), indent=1)

    dtrain, dval = Data(a.ds, sweeps(train), a.label, device), Data(a.ds, sweeps(val), a.label, device)
    hw = dtrain.items[0][2].shape[1:]
    model = build_model(device, a.head, (a.seq, *hw))
    head = Head(a.method, device, a.n_cls)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[3000, 4500], gamma=0.1)
    scaler = torch.cuda.amp.GradScaler()
    log, best, t0 = [], (np.inf, -1), time.time()
    for it in range(1, a.iters + 1):
        model.train()
        x, y = dtrain.batch(a.bs, left, right, rng)
        opt.zero_grad()
        with torch.autocast('cuda', torch.float16):
            loss = head.loss(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % a.val_every == 0 or it == a.iters:
            model.eval()
            mae = float(np.mean([abs(fold90(p - g)) for *_, g, p in dval.predict(model, head, left, right, step=10)]))
            log.append((it, round(loss.item(), 4), round(mae, 3), round(time.time() - t0, 1)))
            print(f'{name} it {it} loss {loss.item():.3f} val MAE {mae:.2f} ({time.time() - t0:.0f}s)', flush=True)
            if mae < best[0]:
                best = (mae, it)
                torch.save(model.state_dict(), f'{rd}/best.pt')
    write_csv(f'{rd}/train_log.csv', ['iter', 'loss', 'val_mae', 'sec'], log)
    cfg.update(best_iter=best[1], best_val_mae=best[0], train_sec=round(time.time() - t0, 1))
    json.dump(cfg, open(f'{rd}/config.json', 'w'), indent=1)
    del dtrain
    model.load_state_dict(torch.load(f'{rd}/best.pt'))
    model.eval()
    write_csv(f'{rd}/pred_test.csv', ['sweep', 'group', 'frame', 'gt', 'pred'],
              Data(a.ds, sweeps(test), a.label, device).predict(model, head, left, right))
    x = torch.rand(1, 1, a.seq, *hw, device=device)
    with torch.no_grad(), torch.autocast('cuda', torch.float16):
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200):
            head.predict(model(x))
        torch.cuda.synchronize()
    json.dump(dict(ms_per_window=(time.perf_counter() - t) / 200 * 1000, input=list(x.shape),
                   gpu=torch.cuda.get_device_name(device)), open(f'{rd}/runtime.json', 'w'))
    print(f'{name} done, best iteration {best[1]}, val MAE {best[0]:.2f}', flush=True)


if __name__ == '__main__':
    main()
