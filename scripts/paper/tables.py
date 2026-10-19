"""Tables of the paper (CSV + LaTeX) from all cross-validation runs -> WORK_DIR/paper/

Table 1 (tab_angles): mean absolute yaw error per frame, mean +- SD over five folds (run names as in README).
Table 2 (tab_correction): SegThy field of view (offline / causal) and Dice of the four plane versions on the same
recoverable pixels.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from yawest.metrics import GROUPS, old_run_metrics, tusrec_run_metrics  # noqa: E402

OUT = config.PAPER_WORK


def ms(v, d=1):
    v = np.asarray(v, dtype=float)
    return f'{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}'


def runs(work, name):
    rds = [rd for rd in sorted(glob.glob(f'{work}/runs/{name}_f[0-4]')) if os.path.exists(f'{rd}/runtime.json')]
    assert len(rds) == 5, (name, len(rds))
    return rds


def table_angles():
    rows = [('Classification (16 bins)', 'cls_causal', 'cls_causal'),
            ('Direct regression', 'direct_causal_flat', 'direct_causal_flat'),
            ('Heatmap regression', 'heat_causal', 'heat_causal'),
            ('Heatmap regression, centred window$^a$', 'heat_centered', 'heat_centered'),
            ('Heatmap regression + 50\\,\\% real$^b$', None, 'heat_causal_real50'),
            ('Heatmap regression, real only$^b$', None, 'heat_causal_real100')]
    cols = ['arm_all', 'arm_real45', 'segthy', 'tus_real', 'tus_holdout']
    recs, base = [], {}
    for label, old, tus in rows:
        r = {'method': label}
        if old:
            arm = [old_run_metrics(rd) for rd in runs(config.OLD_WORK, f'arm_{old}')]
            thy = [old_run_metrics(rd) for rd in runs(config.OLD_WORK, f'segthy_{old}')]
            r.update(arm_all=[x['mae'] for x in arm], arm_real45=[x['pm45_mae'] for x in arm], segthy=[x['mae'] for x in thy])
            for suf, key in [('unc', 'uncorrected'), ('const', 'const')]:
                base.setdefault(f'arm_all_{suf}', [x[key] for x in arm])
                base.setdefault(f'arm_real45_{suf}', [x[f'pm45_{key}'] for x in arm])
                base.setdefault(f'segthy_{suf}', [x[key] for x in thy])
        tm = [tusrec_run_metrics(rd) for rd in runs(config.TUS_WORK, tus)]
        r.update(tus_real=[x['real_mae'] for x in tm], tus_holdout=[x['holdout_mae'] for x in tm])
        for suf, key in [('unc', 'uncorrected'), ('const', 'const')]:
            base.setdefault(f'tus_real_{suf}', [x[f'real_{key}'] for x in tm])
            base.setdefault(f'tus_holdout_{suf}', [x[f'holdout_{key}'] for x in tm])
        recs.append(r)
    lines = [r'\begin{tabular}{lccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{Forearm (in-house)} & SegThy & \multicolumn{2}{c}{TUS-REC2024} \\',
             r'Method & all & real $\pm45^\circ$ & all & CV & hold-out \\', r'\midrule']
    csv = []
    for label, suf in [('Zero rotation', 'unc'), ('Constant (mean training yaw)', 'const')]:
        vals = [ms(base[f'{c}_{suf}']) for c in cols]
        lines.append(f'{label} & ' + ' & '.join(vals) + r' \\')
        csv.append([label] + vals)
    lines.append(r'\midrule')
    for r in recs:
        vals = [ms(r[c]) if c in r else '--' for c in cols]
        lines.append(f"{r['method']} & " + ' & '.join(vals) + r' \\')
        csv.append([r['method']] + vals)
    lines += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/tab_angles.tex', 'w').write('\n'.join(lines) + '\n')
    pd.DataFrame(csv, columns=['method'] + cols).to_csv(f'{OUT}/tab_angles.csv', index=False)
    print('\n'.join(lines))


def table_correction():
    off = pd.read_csv(f'{config.OLD_WORK}/results/correction_segthy.csv')
    cau = pd.read_csv(f'{config.OLD_WORK}/results/correction_causal_segthy_W0.csv')
    for d in (off, cau):
        d['a'] = d.group.map(dict(enumerate(GROUPS))).abs()
        if 'fov' not in d:                       # older result files
            d['fov'] = d['mask_frac']
    lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{FOV} & \multicolumn{4}{c}{Dice (same visible pixels)} \\',
             r'$|\alpha|$ & offline & causal & reference & rotated & corr.\ (pred.) & corr.\ (GT) \\', r'\midrule']
    csv = []
    for a in [0.0, 22.5, 45.0, 67.5]:
        x, y = off[off.a == a], cau[cau.a == a]
        vals = [ms(x.fov, 2), ms(y.fov, 2), ms(x.dice_maskin_ref, 2), ms(x.dice_maskin_rot, 2),
                ms(x.dice_maskin_corr_pred, 2), ms(x.dice_maskin_corr_gt, 2)]
        lines.append(f'${a:g}^\\circ$ & ' + ' & '.join(vals) + r' \\')
        csv.append([f'|a|={a:g}'] + vals)
    x = off[off.a > 0]
    vals = [ms(x.fov, 2), '', ms(x.dice_full_ref, 2), ms(x.dice_full_rot, 2), ms(x.dice_full_corr_pred, 2), ms(x.dice_full_corr_gt, 2)]
    lines += [r'\midrule', r'all $\neq 0^\circ$, full input & ' + ' & '.join(vals) + r' \\', r'\bottomrule', r'\end{tabular}']
    csv.append(['full input, |a|>0'] + vals)
    open(f'{OUT}/tab_correction.tex', 'w').write('\n'.join(lines) + '\n')
    pd.DataFrame(csv, columns=['row', 'fov_offline', 'fov_causal', 'reference', 'rotated', 'corr_pred', 'corr_gt']).to_csv(
        f'{OUT}/tab_correction.csv', index=False)
    print('\n'.join(lines))
    arm = f'{config.OLD_WORK}/results/correction_arm.csv'
    if os.path.exists(arm):
        s = pd.read_csv(arm)
        for lab, sel in [('real +-45', s.real), ('simulated', ~s.real)]:
            print(f'forearm SSIM {lab}: rotated {ms(s[sel].ssim_rot, 2)}, corrected (pred.) {ms(s[sel].ssim_corr_pred, 2)}, '
                  f'corrected (GT) {ms(s[sel].ssim_corr_gt, 2)}')


if __name__ == '__main__':
    table_angles()
    table_correction()
