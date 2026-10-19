"""SegThy segmentation model per cross-validation fold, trained only on the training and validation subjects of the fold.

2D SegResNet (4 classes, init_filters 32), Dice loss, Adam 1e-4, StepLR(10, 0.5), 100 epochs, batch size 32,
every fifth slice with labels, padded to 224 x 320. Training slices: exact 0 deg planes extracted from the aligned
volumes. The model of the last epoch is stored (no selection on test data).
Usage: python 03_train_seg_segthy.py <fold> <gpu>  ->  WORK_DIR/inhouse_segthy/seg/segthy_seg_f<fold>.pt
"""
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import torch  # noqa: E402
from monai.losses import DiceLoss  # noqa: E402

import config  # noqa: E402
from yawest.correction import load_vol, make_seg_model, pad, segthy_volume_files, slice_vol, zero_poses  # noqa: E402

split = importlib.import_module('02_train_eval').split


def main(fold, gpu):
    device = f'cuda:{gpu}'
    torch.manual_seed(0)
    train, val, test = split(16, fold, 2)
    subj = json.load(open(f'{config.OLD_WORK}/cache/segthy/meta.json'))['subject_of_sweep']
    us, lab = segthy_volume_files()
    X, Y = [], []
    for k in [k for k in range(32) if subj[k] in train + val]:
        T0 = zero_poses(k, device)
        img, seg = slice_vol(T0, load_vol(us[k], device)), slice_vol(T0, load_vol(lab[k], device), nearest=True)
        keep = [i for i in range(len(seg)) if seg[i].sum() > 0][::5]
        X.append(img[keep].cpu())
        Y.append(seg[keep].cpu())
    X, Y = torch.cat(X), torch.cat(Y)
    print(f'fold {fold}: {len(X)} slices', flush=True)
    model = make_seg_model(device)
    loss_fn = DiceLoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    g = torch.Generator().manual_seed(0)
    for ep in range(100):
        model.train()
        perm, tot = torch.randperm(len(X), generator=g), 0
        for b in range(0, len(X), 32):
            idx = perm[b:b + 32]
            opt.zero_grad()
            loss = loss_fn(model(pad(X[idx][:, None].to(device))), pad(Y[idx][:, None].to(device)))
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if ep % 10 == 9:
            print(f'fold {fold} epoch {ep + 1} loss {tot / len(X):.4f}', flush=True)
    os.makedirs(f'{config.OLD_WORK}/seg', exist_ok=True)
    torch.save(dict(state=model.state_dict(), train_subjects=train + val, test_subjects=test),
               f'{config.OLD_WORK}/seg/segthy_seg_f{fold}.pt')


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
