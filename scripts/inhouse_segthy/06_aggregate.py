"""In-house forearm and SegThy: metrics of all finished runs, mean +- SD over folds -> results/summary_by_run.csv"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import pandas as pd  # noqa: E402

import config  # noqa: E402
from yawest.metrics import old_run_metrics  # noqa: E402


def main():
    df = pd.DataFrame([old_run_metrics(rd) for rd in sorted(glob.glob(f'{config.OLD_WORK}/runs/*_f[0-4]'))
                       if os.path.exists(f'{rd}/runtime.json')])
    df.round(3).to_csv(f'{config.OLD_WORK}/results/summary_by_run.csv', index=False)
    keys = ['ds', 'method', 'window', 'head', 'lr', 'seq', 'n_cls']
    cols = [c for c in ['mae', 'mae_cum', 'uncorrected', 'const', 'pm45_mae', 'best_val', 'ms_per_window'] if c in df]
    pd.set_option('display.width', 250)
    print(df.groupby(keys)[cols].agg(['mean', 'std']).round(2).to_string())


if __name__ == '__main__':
    main()
