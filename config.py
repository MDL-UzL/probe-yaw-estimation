"""Paths. Set DATA_ROOT (input data) and WORK_DIR (caches, runs, results) via environment variables."""
import os

DATA_ROOT = os.environ.get('DATA_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
WORK_DIR = os.environ.get('WORK_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))

# input data (see README for the expected layout)
TUSREC_DIR = os.path.join(DATA_ROOT, 'tusrec2024')                 # train_part1/, train_part2/, val/, calib_matrix.csv
INHOUSE_RAW_DIR = os.path.join(DATA_ROOT, 'inhouse', 'raw')         # <subject>/LH_{pm0,p45,m45}_L_top.h5
INHOUSE_ROT = os.path.join(DATA_ROOT, 'inhouse', 'data_rotation.pth')
SEGTHY_ALIGNED_DIR = os.path.join(DATA_ROOT, 'segthy', 'aligned')   # {train,test}_{US,label}/*.nii.gz
SEGTHY_ROT = os.path.join(DATA_ROOT, 'segthy', 'data_rotation_segthy.pth')

# outputs
TUS_WORK = os.path.join(WORK_DIR, 'tusrec')
OLD_WORK = os.path.join(WORK_DIR, 'inhouse_segthy')
PAPER_WORK = os.path.join(WORK_DIR, 'paper')

for d in [TUS_WORK, OLD_WORK, PAPER_WORK]:
    for sub in ['cache', 'runs', 'results', 'logs']:
        os.makedirs(os.path.join(d, sub), exist_ok=True)
