"""TUS-REC2024: metrics of all finished runs, mean +- SD over folds -> results/summary_by_run.csv, summary_by_config.csv"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import pandas as pd  # noqa: E402

import config  # noqa: E402
from yawest.metrics import tusrec_run_metrics  # noqa: E402


def main():
    R = f'{config.TUS_WORK}/results'
    df = pd.DataFrame([tusrec_run_metrics(rd) for rd in sorted(glob.glob(f'{config.TUS_WORK}/runs/*_f[0-4]'))
                       if os.path.exists(f'{rd}/runtime.json')])
    df.round(3).to_csv(f'{R}/summary_by_run.csv', index=False)
    keys = ['method', 'window', 'train', 'head', 'lr']
    num = [c for c in df.select_dtypes('number').columns if c not in ('fold', 'lr')]
    agg = df.groupby(keys)[num].agg(['mean', 'std', 'count'])
    agg.round(3).to_csv(f'{R}/summary_by_config.csv')
    cols = ['real_mae', 'real_mae_cum', 'real_sweep_mae', 'real_sweep_corr', 'real_const', 'real_uncorrected',
            'sim_mae', 'holdout_mae', 'holdout_const', 'best_val', 'ms_per_window']
    pd.set_option('display.width', 250)
    print(df.groupby(keys)[cols].agg(['mean', 'std']).round(2).T.to_string())


if __name__ == '__main__':
    main()
