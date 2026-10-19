"""TUS-REC2024: natural variation of probe tilt and rock (poses only, no training).

Reference frame per arm: z = anatomical axis f (as for the yaw), x = mean axial direction of the straight
perpendicular sweeps orthogonalised to f, y = z x x. Per frame (a = axial axis):
tilt = atan2(a.z, a.x) (inclination along the arm), rock = atan2(a.y, a.x) (inclination across the arm).
Output: results/tilt_rock_per_sweep.csv, results/tilt_rock_summary.csv
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from yawest.tusrec import local_frames, scan_files  # noqa: E402
from yawest.yaw import pca_axis, yaw_deg  # noqa: E402


def main():
    files = {(s, n): t for s, n, f, t, sp in scan_files()}
    rows = []
    for s in sorted({s for s, _ in files}):
        for arm in ['LH', 'RH']:
            geo = {}
            for o in ['Per', 'Par']:
                for form in 'LCS':
                    for d in ['DtP', 'PtD']:
                        name = f'{arm}_{o}_{form}_{d}'
                        with h5py.File(files[(s, name)], 'r') as h:
                            geo[name] = local_frames(h['tforms'][:])
            dirs = []
            for d in ['DtP', 'PtD']:
                v, _ = pca_axis(geo[f'{arm}_Per_L_{d}'][0])
                dirs.append(v if not dirs or v @ dirs[0] >= 0 else -v)
            f = (dirs[0] + dirs[1]) / np.linalg.norm(dirs[0] + dirs[1])
            a_mean = np.concatenate([geo[f'{arm}_Per_L_{d}'][1] for d in ['DtP', 'PtD']]).mean(0)
            x = a_mean - (a_mean @ f) * f
            x /= np.linalg.norm(x)
            y = np.cross(f, x)
            for name, (centre, a, l, n, _) in geo.items():
                tilt, rock, yw = np.degrees(np.arctan2(a @ f, a @ x)), np.degrees(np.arctan2(a @ y, a @ x)), yaw_deg(a, n, f)
                o, form, d = name.split('_')[1:]
                rows.append(dict(subject=s, arm=arm, orient=o, form=form, dir=d, yaw_mean=yw.mean(), yaw_range=np.ptp(yw),
                                 tilt_mean=tilt.mean(), tilt_range=np.ptp(tilt), rock_mean=rock.mean(), rock_range=np.ptp(rock)))
    df = pd.DataFrame(rows)
    df.round(2).to_csv(f'{config.TUS_WORK}/results/tilt_rock_per_sweep.csv', index=False)
    summ = []
    for (o, form), g in df.groupby(['orient', 'form']):
        r = dict(orient=o, form=form, n=len(g))
        for k in ['yaw', 'tilt', 'rock']:
            r.update({f'{k}_mean_p5': g[f'{k}_mean'].quantile(0.05), f'{k}_mean_p95': g[f'{k}_mean'].quantile(0.95),
                      f'{k}_mean_sd': g[f'{k}_mean'].std(), f'{k}_range_median': g[f'{k}_range'].median(),
                      f'{k}_range_p95': g[f'{k}_range'].quantile(0.95)})
        summ.append(r)
    pd.DataFrame(summ).round(2).to_csv(f'{config.TUS_WORK}/results/tilt_rock_summary.csv', index=False)
    print(pd.DataFrame(summ).round(1).T.to_string())


if __name__ == '__main__':
    main()
