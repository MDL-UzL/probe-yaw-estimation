# Straightening the Path: Real-Time Image-Based Probe Yaw Estimation for Freehand Ultrasound Guidance

Code for the experiments of the paper. A 3D convolutional encoder estimates the yaw of the ultrasound probe (rotation
about the compression axis) relative to the anatomy from a causal window of the current and the 19 preceding frames.
Three output strategies are compared (classification, direct regression, classification-based "heatmap" regression).
In addition, rotation-corrected views are obtained by reconstructing the sweep and re-slicing it with the predicted
angle.

## Installation

Tested with Python 3.9, PyTorch 2.4 (CUDA) and PyTorch3D 0.7.8.

```bash
conda create -n yawest python=3.9 && conda activate yawest
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# PyTorch3D: see https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md
```

## Data

Paths are configured via environment variables (see `config.py`):

```bash
export DATA_ROOT=/path/to/data      # input data
export WORK_DIR=/path/to/work       # caches, runs and results (created automatically)
```

Expected layout of `DATA_ROOT`:

```
tusrec2024/            TUS-REC2024 training and validation data (Zenodo: 10.5281/zenodo.11178509,
  calib_matrix.csv       10.5281/zenodo.11180795, 10.5281/zenodo.12979481; CC BY-NC-SA 4.0)
  train_part1/<subject>/*.h5,  train_part2/<subject>/*.h5
  val/frames/<subject>/*.h5,   val/transfs/<subject>/*.h5
segthy/
  aligned/{train,test}_US/*_US_aligned.nii.gz      SegThy volumes [Kroenke et al., PLoS One 2022], aligned with the
  aligned/{train,test}_label/*_aligned.nii.gz      acquisition axis (the alignment step is not part of this repository)
  data_rotation_segthy.pth                         created by scripts/data/prepare_segthy.py
inhouse/
  raw/<subject>/LH_{pm0,p45,m45}_L_top.h5          tracked forearm sweeps (not publicly available)
  data_rotation.pth                                created by scripts/data/prepare_inhouse.py
```

Data sources:

| Dataset | Source | License |
|---|---|---|
| TUS-REC2024 | Zenodo 10.5281/zenodo.11178509, 10.5281/zenodo.11180795, 10.5281/zenodo.12979481 | CC BY-NC-SA 4.0 |
| SegThy | Kroenke et al., PLoS One 17(7):e0268550, 2022 (https://www.cs.cit.tum.de/camp/publications/segthy-dataset/); subset with manual annotations of thyroid, carotid artery and jugular vein | CC BY |
| Forearm (in-house) | tracked sweeps of 21 volunteers | not publicly available |

The in-house forearm dataset cannot be shared; the TUS-REC2024 and SegThy experiments can be reproduced with public data.

## Ground truth

The yaw of a frame is the signed angle between the image-plane normal and the anatomical axis, measured about the
axial (compression) axis and folded to [-90 deg, 90 deg). The anatomical axis is the first principal axis of the probe
positions of the subject's straight sweep(s) (`yawest/yaw.py`). A simulated rotation by +theta increases the yaw by
+theta (self-test in `scripts/tusrec/01_inventory_gt_yaw.py`).

## Reproducing the results

All training runs use subject-wise 5-fold cross-validation with an inner validation set for checkpoint selection.
`scripts/run_queue.py` runs the five folds of one configuration on the given GPUs and appends `_f<k>` to the run name;
the run names below are those expected by the table and figure scripts.

```bash
# 1. data preparation
python scripts/data/prepare_segthy.py
python scripts/data/prepare_inhouse.py                       # in-house data only

# 2. TUS-REC2024
python scripts/tusrec/01_inventory_gt_yaw.py
python scripts/tusrec/02_build_cache.py 0                    # GPU 0; optional: <gpu> <k> <n> to parallelise
python scripts/tusrec/02_build_cache.py selftest 0
Q="python scripts/run_queue.py --gpus 0,1 --work tusrec --"
$Q tusrec/03_train_eval.py --method heat   --window causal   --folds 0,1,2,3,4 --name heat_causal
$Q tusrec/03_train_eval.py --method heat   --window centered --folds 0,1,2,3,4 --name heat_centered
$Q tusrec/03_train_eval.py --method heat   --window causal   --real_frac 0.5 --folds 0,1,2,3,4 --name heat_causal_real50
$Q tusrec/03_train_eval.py --method heat   --window causal   --real_frac 1.0 --folds 0,1,2,3,4 --name heat_causal_real100
$Q tusrec/03_train_eval.py --method cls    --window causal   --lr 1e-3 --folds 0,1,2,3,4 --name cls_causal
$Q tusrec/03_train_eval.py --method direct --window causal   --lr 1e-3 --head flat --folds 0,1,2,3,4 --name direct_causal_flat
python scripts/tusrec/04_aggregate.py
python scripts/tusrec/05_tilt_rock_stats.py

# 3. in-house forearm (arm) and SegThy
python scripts/inhouse_segthy/01_build_cache.py segthy
python scripts/inhouse_segthy/01_build_cache.py arm
Q="python scripts/run_queue.py --gpus 0,1 --work inhouse_segthy --"
for DS in arm segthy; do
  $Q inhouse_segthy/02_train_eval.py --ds $DS --method heat   --window causal   --folds 0,1,2,3,4 --name ${DS}_heat_causal
  $Q inhouse_segthy/02_train_eval.py --ds $DS --method heat   --window centered --folds 0,1,2,3,4 --name ${DS}_heat_centered
  $Q inhouse_segthy/02_train_eval.py --ds $DS --method cls    --window causal --lr 1e-3 --folds 0,1,2,3,4 --name ${DS}_cls_causal
  $Q inhouse_segthy/02_train_eval.py --ds $DS --method direct --window causal --lr 1e-3 --head flat --folds 0,1,2,3,4 --name ${DS}_direct_causal_flat
  for S in 1 5 10 40; do        # ablation: window length
    $Q inhouse_segthy/02_train_eval.py --ds $DS --method heat --window causal --seq $S --folds 0,1,2,3,4 --name ${DS}_heat_causal_seq$S
  done
  for C in 4 8 32 64; do        # ablation: number of classes
    $Q inhouse_segthy/02_train_eval.py --ds $DS --method cls --window causal --lr 1e-3 --n_cls $C --folds 0,1,2,3,4 --name ${DS}_cls_causal_cls$C
  done
done
python scripts/inhouse_segthy/06_aggregate.py

# 4. rotation correction (SegThy segmentation, forearm image similarity)
for F in 0 1 2 3 4; do python scripts/inhouse_segthy/03_train_seg_segthy.py $F 0; done
python scripts/inhouse_segthy/04_correction_eval.py segthy segthy_heat_causal 0
python scripts/inhouse_segthy/04_correction_eval.py arm arm_heat_causal 0
python scripts/inhouse_segthy/05_correction_causal.py 0 0      # causal reconstruction from all frames acquired so far

# 5. tables and figures (WORK_DIR/paper)
python scripts/paper/tables.py
python scripts/paper/fig_ablation.py
python scripts/paper/fig_tusrec.py
python scripts/paper/fig_guidance.py 0
python scripts/paper/stats.py                                # per-subject errors, bootstrap CIs, Wilcoxon tests
python scripts/paper/gt_uncertainty.py                       # uncertainty of the anatomical axis
python scripts/paper/guidance_window.py                      # cumulative vs. sliding-window guidance, step test
```

| Paper | Script |
|---|---|
| Table 1 (yaw error) | `scripts/paper/tables.py` (`tab_angles`) |
| Table 2 (correction, FOV) | `scripts/paper/tables.py` (`tab_correction`) |
| Ablations (window length, number of classes) | `scripts/paper/fig_ablation.py` |
| TUS-REC2024 figure | `scripts/paper/fig_tusrec.py` |
| Guidance figure (Fig. 2) | `scripts/paper/fig_guidance.py` |
| Confidence intervals and paired tests | `scripts/paper/stats.py` |
| Ground-truth uncertainty (anatomical axis) | `scripts/paper/gt_uncertainty.py` |
| Guidance smoothing (cumulative mean vs. sliding window) | `scripts/paper/guidance_window.py` |
| Tilt and rocking in TUS-REC2024 | `scripts/tusrec/05_tilt_rock_stats.py` |
| Run times | `runtime.json` of each run (angle estimation) |

## Run configurations and training logs

`runs/` contains `config.json` (hyper-parameters, subject split, selected iteration), `train_log.csv` (training loss and
inner-validation error every 500 iterations) and `runtime.json` of every cross-validation run used in the paper, named as
in the commands above. The configurations were written by an earlier version of the training scripts and may contain
additional fields; `runs/RUN_NAMES.csv` lists the original run names. Model weights are not included.

## Model weights

Weights of the models trained on public data (TUS-REC2024: 30 yaw models; SegThy: 60 yaw models and 5 segmentation
models) are available at [LINK TO BE ADDED], with loading instructions and checksums. Models trained on the in-house
forearm data are not released.

## Repository structure

```
config.py                 paths (DATA_ROOT, WORK_DIR)
yawest/yaw.py             ground-truth yaw definition
yawest/model.py           network, prediction heads, input pre-processing
yawest/tusrec.py          TUS-REC2024 calibration, crops, re-slicing of reconstructed sweeps
yawest/correction.py      reconstruction with validity weighting, re-slicing, evaluation helpers
yawest/metrics.py         per-run metrics and baselines
yawest/recon/             differentiable voxelisation and plane extraction (see NOTICE.md)
scripts/                  data preparation, training/evaluation, tables and figures
runs/                     configurations and training logs of the reported runs
```

## License

The code is released under the MIT license (see `LICENSE`), except for `yawest/recon/`, see `yawest/recon/NOTICE.md`.
The TUS-REC2024 data are licensed under CC BY-NC-SA 4.0 by their authors.
