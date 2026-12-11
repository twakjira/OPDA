# Quick start

This page reconstructs the office scene of ETH3D from twelve training photographs with OPDA and evaluates the
reconstruction against the ground truth laser scans. The commands assume the setup of [Installation](installation.md)
and use the folders below.

| Variable | Content |
|---|---|
| `OPDA` | Local copy of the repository |
| `ETH3D_ROOT` | Extracted ETH3D archives |
| `DATA` | Prepared scenes |
| `OUT` | Trained models and results |

```bash
export OPDA=/path/to/OPDA
export ETH3D_ROOT=/path/to/eth3d
export DATA=/path/to/data
export OUT=/path/to/runs
export PYTHONPATH=$OPDA
```

## 1. Download the office scene

```bash
mkdir -p $ETH3D_ROOT
cd $ETH3D_ROOT
wget https://www.eth3d.net/data/office_dslr_undistorted.7z
wget https://www.eth3d.net/data/office_dslr_scan_eval.7z
7z x office_dslr_undistorted.7z
7z x office_dslr_scan_eval.7z
```

The two archives are listed for the office in the training data of the high-resolution multi-view benchmark on the
[ETH3D datasets page](https://www.eth3d.net/datasets). The first archive contains the 26 undistorted photographs with the
camera calibration, and the second archive contains the laser scans for the evaluation.

```text
$ETH3D_ROOT/office/
  dslr_calibration_undistorted/     cameras.txt, images.txt, points3D.txt
  images/dslr_images_undistorted/   DSC_0219.JPG to DSC_0255.JPG
  dslr_scan_eval/                   scan1.ply, scan2.ply, scan_alignment.mlp
```

## 2. Prepare the scene

```bash
conda activate opda
python $OPDA/scripts/prepare_eth3d.py --eth3d $ETH3D_ROOT --out $DATA --scenes office
```

The script sorts the photographs by file name, numbers them, and downsamples them by a factor of four. It writes the
camera calibration with the numbered file names, the split with the twelve training photographs of `configs/splits.json`,
and the depth bounds of every photograph. The initial points are triangulated with COLMAP from the twelve training
photographs with the known camera poses.

```text
$DATA/office/
  images_numbered/           00000000.jpg to 00000025.jpg
  name_map.json              numbered names and ETH3D file names
  sparse/0/                  cameras.txt, images.txt, points3D.txt
  pair.txt                   source views of every photograph
  poses_bounds.npy           camera poses and depth bounds
  split_12.json              training and evaluation views
  12_views/dense/fused.ply   initial points
```

| Option | Default | Meaning |
|---|---|---|
| `--eth3d` | required | Folder with the ETH3D scene folders |
| `--out` | required | Output folder, with one folder for each scene |
| `--scenes` | the 13 scenes of `configs/splits.json` | Scenes to prepare |
| `--downscale` | 4 | Downsampling factor of the photographs |

## 3. Predict the depth prior

```bash
conda activate opda_depth
python $OPDA/scripts/precompute_depth.py $DATA/office
```

The script predicts the metric depth of every training photograph with the Depth Anything 3 model
`depth-anything/DA3NESTED-GIANT-LARGE-1.1` on the GPU. The model is loaded with `from_pretrained` and downloaded
at the first use. The focal lengths and the principal point of the ETH3D calibration are passed to the model.

```text
$DATA/office/metric_depth/   00000000.npy, 00000002.npy, ..., 00000025.npy
```

The folder contains one file for each of the twelve training photographs.

| Option | Default | Meaning |
|---|---|---|
| `scenes` | required | One or more prepared scene folders |
| `--n_views` | 12 | Number of training photographs, selecting `split_<n_views>.json` |

## 4. Train OPDA

```bash
conda activate opda
cd /path/to/SparseSurf
python -m opda.train -s $DATA/office -m $OUT/office/opda/seed0 --images images_numbered \
    --resolution 1 --n_views 12 --eval --method opda --seed 0 --quiet
```

The command is started from the folder of the patched SparseSurf code, with the FoundationStereo checkpoint set as in
[Installation](installation.md). The training runs on the GPU for 7,000 iterations. From iteration 500, the observation
partition and the scale fit are recomputed every 250 iterations, and the OPDA loss is added to the SparseSurf objective.

```text
$OUT/office/opda/seed0/
  cfg_args                                    options of the run
  cameras.json                                cameras of the scene
  input.ply                                   initial points
  log_images/                                 500.jpg, 1000.jpg, ..., 7000.jpg
  point_cloud/iteration_7000/point_cloud.ply  Gaussian primitives at the final iteration
```

| Option | Default | Meaning |
|---|---|---|
| `-s`, `--source_path` | empty | Prepared scene folder |
| `-m`, `--model_path` | empty | Output folder of the run |
| `--images` | `images` | Image folder of the scene, `images_numbered` for the prepared scenes |
| `--resolution` | -1 | Image resolution, where 1 keeps the size of the prepared photographs |
| `--n_views` | 3 | Number of training photographs, 12 in this study, selecting `split_12.json` and `12_views/dense/fused.ply` |
| `--eval` | off | Trains on the training photographs of the split and keeps the remaining photographs as evaluation views |
| `--method` | `opda` | `opda` for OPDA, `sparsesurf` for SparseSurf without the OPDA loss, or `global` for the scale fit and the depth loss on all valid pixels |
| `--seed` | 0 | Random seed |
| `--iterations` | 7000 | Number of training iterations |
| `--save_iterations` | none | Additional iterations for saving the Gaussian primitives, with the final iteration always saved |
| `--foundation_stereo_ckpt` | empty | Path of the FoundationStereo checkpoint, checked before `FOUNDATION_STEREO_CKPT` |
| `--quiet` | off | Suppresses the console output |

The remaining options are those of SparseSurf and keep their default values. The command `python -m opda.train --help`
lists them.

## 5. Evaluate against the ground truth laser scans

```bash
python $OPDA/scripts/evaluate_eth3d.py -m $OUT/office/opda/seed0 --scan $ETH3D_ROOT/office \
    --evaluator /path/to/multi-view-evaluation/build/ETH3DMultiViewEvaluation
```

The script takes the Gaussian centers with finite coordinates at the last saved iteration and passes them to the ETH3D
evaluation program with the laser scans of `dslr_scan_eval`. No similarity alignment is applied. The result is written
to `$OUT/office/opda/seed0/eth3d.json`.

| Option | Default | Meaning |
|---|---|---|
| `-m`, `--model` | required | Folder of the run |
| `--scan` | required | ETH3D scene folder with `dslr_scan_eval` |
| `--evaluator` | required | Executable of the ETH3D evaluation program |

| Field of `eth3d.json` | Meaning |
|---|---|
| `tolerances_m` | Distance thresholds in meters: 0.002, 0.005, 0.01, 0.02, 0.025, and 0.05 |
| `accuracy` | Accuracy at each distance threshold |
| `completeness` | Completeness at each distance threshold |
| `f1` | F-score at each distance threshold |
| `points` | Number of evaluated Gaussian centers |

The F-score at 25 mm is the fifth entry of `f1`.

```bash
python -c "import json; r = json.load(open('$OUT/office/opda/seed0/eth3d.json')); print(r['f1'][r['tolerances_m'].index(0.025)])"
```

For the office, the reported F-score of OPDA at 25 mm is 0.438, with a sample standard deviation of 0.008 over the
seeds 0, 1, and 2.

## 6. Compare with SparseSurf

```bash
cd /path/to/SparseSurf
python -m opda.train -s $DATA/office -m $OUT/office/sparsesurf/seed0 --images images_numbered \
    --resolution 1 --n_views 12 --eval --method sparsesurf --seed 0 --quiet
python $OPDA/scripts/evaluate_eth3d.py -m $OUT/office/sparsesurf/seed0 --scan $ETH3D_ROOT/office \
    --evaluator /path/to/multi-view-evaluation/build/ETH3DMultiViewEvaluation
```

The option `--method sparsesurf` trains the SparseSurf backbone with the same photographs, initial points, and seed. For
the office, the reported F-score of SparseSurf at 25 mm is 0.325, with a sample standard deviation of 0.017. The runs are
stored as `$OUT/<scene>/<method>/seed<r>`, the layout read by the statistical tests of
[Reproducing the results](reproduce.md).
