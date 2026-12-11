# Reproducing the results

The commands below use the environments of [Installation](installation.md) and the variables `OPDA`, `ETH3D_ROOT`,
`DATA`, `OUT`, and `PYTHONPATH` of [Quick start](quickstart.md). Three more variables list the scenes and the executable
of the ETH3D evaluation program.

```bash
SCENES="terrace pipes office courtyard electro facade delivery_area"
HELDOUT="kicker meadow playground relief relief_2 terrains"
EVALUATOR=/path/to/multi-view-evaluation/build/ETH3DMultiViewEvaluation
```

Every run is stored as `$OUT/<scene>/<method>/seed<r>`. The statistical tests read the names of the method folders from
their options, and this page uses the names below.

| Folder | Configuration | Command | Iterations |
|---|---|---|---:|
| `opda` | OPDA | `python -m opda.train --method opda` in the SparseSurf code | 7,000 |
| `sparsesurf` | SparseSurf | `python -m opda.train --method sparsesurf` in the SparseSurf code | 7,000 |
| `global` | Scale fit and depth loss on all valid pixels | `python -m opda.train --method global` in the SparseSurf code | 7,000 |
| `3dgs` | 3DGS | `python train.py` in the 3DGS code | 30,000 |
| `2dgs` | 2DGS | `python train.py` in the 2DGS code | 30,000 |
| `2dgs_opda` | 2DGS with the OPDA loss | `python train.py --opda` in the 2DGS code | 30,000 |

## 1. Data

The experiments use the 13 scenes of the ETH3D high-resolution multi-view benchmark with public laser scans. Seven scenes
form the main comparison, and six scenes are held out.

| Scene | Folder | Setting | Photographs | Evaluation views | Use |
|---|---|---|---:|---:|---|
| Terrace | `terrace` | Outdoor terrace | 23 | 11 | Main comparison |
| Pipes | `pipes` | Industrial hall | 14 | 2 | Main comparison |
| Office | `office` | Office interior | 26 | 14 | Main comparison |
| Courtyard | `courtyard` | Exterior courtyard | 38 | 26 | Main comparison |
| Electro | `electro` | Building exterior | 45 | 33 | Main comparison |
| Facade | `facade` | Building facade | 76 | 64 | Main comparison |
| Delivery area | `delivery_area` | Industrial hall | 44 | 32 | Main comparison |
| Kicker | `kicker` | Interior room | 31 | 19 | Held-out scene |
| Meadow | `meadow` | Building exterior | 15 | 3 | Held-out scene |
| Playground | `playground` | Outdoor playground | 38 | 26 | Held-out scene |
| Relief | `relief` | Interior relief | 31 | 19 | Held-out scene |
| Relief 2 | `relief_2` | Interior relief | 31 | 19 | Held-out scene |
| Terrains | `terrains` | Interior wall | 42 | 30 | Held-out scene |

```bash
mkdir -p $ETH3D_ROOT
cd $ETH3D_ROOT
for scene in $SCENES $HELDOUT; do
  wget https://www.eth3d.net/data/${scene}_dslr_undistorted.7z
  wget https://www.eth3d.net/data/${scene}_dslr_scan_eval.7z
  7z x ${scene}_dslr_undistorted.7z
  7z x ${scene}_dslr_scan_eval.7z
done

conda activate opda
python $OPDA/scripts/prepare_eth3d.py --eth3d $ETH3D_ROOT --out $DATA
```

Without `--scenes`, the script prepares the 13 scenes. Twelve training photographs of each scene are listed in
`configs/splits.json`, selected at approximately uniform intervals from the ordered image list. The same training
photographs are used for every method, and all remaining photographs are reserved for evaluation. The script compares the
file names of the download with the file names in `configs/splits.json` and stops when they differ. The initial points
are triangulated with COLMAP from the twelve training photographs alone, with SIFT features, exhaustive matching, and the
camera poses of the ETH3D calibration. The photographs are downsampled by a factor of four to approximately 1,550 by
1,035 pixels.

## 2. Depth prior

```bash
conda activate opda_depth
cd $DATA
python $OPDA/scripts/precompute_depth.py $SCENES $HELDOUT
```

The script writes the metric depth of the twelve training photographs of each scene to `$DATA/<scene>/metric_depth`. The
depth prior is read by OPDA, by the configuration `global`, and by 2DGS with the OPDA loss.

## 3. Reconstruction with the four methods

Every method is trained with the seeds 0, 1, and 2, and the runs are paired by seed across the configurations. All
methods use the same training photographs, initial points, and camera poses, with the principal point of the ETH3D
calibration.

SparseSurf and OPDA are trained on the seven scenes and on the six held-out scenes. The commands are started from the
folder of the patched SparseSurf code.

```bash
conda activate opda
cd /path/to/SparseSurf
for scene in $SCENES $HELDOUT; do
  for method in sparsesurf opda; do
    for seed in 0 1 2; do
      python -m opda.train -s $DATA/$scene -m $OUT/$scene/$method/seed$seed --images images_numbered \
          --resolution 1 --n_views 12 --eval --method $method --seed $seed --quiet
    done
  done
done
```

The ablation study uses the configuration `global` on the seven scenes. In this configuration, the scale is fitted on all
valid pixels, and the depth loss is applied to all valid pixels with a predicted depth greater than \(10^{-3}\) m. The
monocular prior, the loss, the schedule, and the remaining settings are those of OPDA.

```bash
for scene in $SCENES; do
  for seed in 0 1 2; do
    python -m opda.train -s $DATA/$scene -m $OUT/$scene/global/seed$seed --images images_numbered \
        --resolution 1 --n_views 12 --eval --method global --seed $seed --quiet
  done
done
```

3DGS is trained on the seven scenes from the folder of the patched 3DGS code.

```bash
cd /path/to/gaussian-splatting
for scene in $SCENES; do
  for seed in 0 1 2; do
    python train.py -s $DATA/$scene -m $OUT/$scene/3dgs/seed$seed --images images_numbered \
        --resolution 1 --n_views 12 --seed $seed --quiet
  done
done
```

2DGS is trained on the seven scenes without and with the OPDA loss from the folder of the patched 2DGS code.

```bash
cd /path/to/2d-gaussian-splatting
for scene in $SCENES; do
  for seed in 0 1 2; do
    python train.py -s $DATA/$scene -m $OUT/$scene/2dgs/seed$seed --images images_numbered \
        --resolution 1 --n_views 12 --seed $seed --quiet
    python train.py -s $DATA/$scene -m $OUT/$scene/2dgs_opda/seed$seed --images images_numbered \
        --resolution 1 --n_views 12 --seed $seed --opda --quiet
  done
done
```

The patches add the options below to `train.py` of 3DGS and 2DGS. The remaining options keep the default values of each
method.

| Option | Default | Meaning |
|---|---|---|
| `--n_views` | 0 | Number of training photographs, where a positive value selects `split_<n_views>.json` and the initial points `<n_views>_views/dense/fused.ply` |
| `--seed` | 0 | Random seed |
| `--opda` | off | 2DGS only, adds the OPDA loss with the settings of [Method](method.md) |

3DGS and 2DGS run for their default 30,000 iterations and save the Gaussian primitives at iterations 7,000 and 30,000.
Both codes open a viewer socket on port 6009, and runs in parallel on one machine receive different values of `--port`.
The three codes train on the first visible GPU, selected with the environment variable `CUDA_VISIBLE_DEVICES`.

## 4. Evaluation against the ground truth laser scans

```bash
conda activate opda
for run in $OUT/*/*/seed*; do
  scene=$(basename $(dirname $(dirname $run)))
  python $OPDA/scripts/evaluate_eth3d.py -m $run --scan $ETH3D_ROOT/$scene --evaluator $EVALUATOR
done
```

The reconstructed point set of every method consists of the Gaussian centers with finite coordinates at the last saved
iteration. The ETH3D evaluation program computes the accuracy, the completeness, and the F-score at distance thresholds of
2, 5, 10, 20, 25, and 50 mm, with 25 mm as the principal threshold. The default parameters of the program are used, and
no similarity alignment or cropping is applied. The result of each run is written to `eth3d.json` in the folder of the
run, with the fields described in [Quick start](quickstart.md).

The mean and the sample standard deviation of the F-score at 25 mm over the seeds are obtained from the result files.

```bash
python - $OUT <<'EOF'
import json
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])
for scene in sorted(p for p in root.iterdir() if p.is_dir()):
    for method in sorted(p for p in scene.iterdir() if p.is_dir()):
        scores = []
        for run in sorted(method.glob("seed*")):
            result = json.loads((run / "eth3d.json").read_text())
            scores.append(result["f1"][result["tolerances_m"].index(0.025)])
        print(scene.name, method.name, round(mean(scores), 3), round(stdev(scores), 3))
EOF
```

The reported means of the four methods for the seven scenes are listed on the [Home](index.md) page.

## 5. Image quality on the evaluation views

```bash
cd /path/to/SparseSurf
for scene in $SCENES; do
  for method in sparsesurf opda; do
    for seed in 0 1 2; do
      python -m opda.evaluate_images -m $OUT/$scene/$method/seed$seed
    done
  done
done
```

The command loads the Gaussian primitives of the last saved iteration, renders the evaluation views on the GPU, and
compares the rendered images with the photographs. The options of the run are read from `cfg_args`, and the LPIPS weights
are downloaded at the first use. The result is written to `images.json` in the folder of the run.

| Field of `images.json` | Meaning |
|---|---|
| `views` | Number of evaluation views |
| `psnr` | Mean PSNR over the evaluation views in dB |
| `ssim` | Mean SSIM over the evaluation views |
| `lpips` | Mean LPIPS over the evaluation views with the VGG network |

| Method | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| SparseSurf | 16.43 | 0.652 | 0.439 |
| OPDA | 16.79 | 0.666 | 0.427 |

The table lists the reported means over the seven scenes and three seeds.

## 6. Statistical tests

The script `scripts/significance.py` compares one method with one or more other methods over a list of scenes. For each
scene, the relative difference of every seed is computed in percent with respect to the mean of the compared method over
the seeds, with the runs paired by seed. The average over the scenes assigns equal weight to each scene. The bootstrap is
applied hierarchically in 20,000 replicates, where the scenes are drawn with replacement and the seeds are drawn with
replacement within each drawn scene. The 2.5th and 97.5th percentiles of the replicates define the 95% confidence
interval. The p-value is twice the smaller of the fractions of replicates not above zero and not below zero, with a
minimum of 1/20,000, and the p-values of one call are adjusted with the Holm procedure over the methods of `--compare`.
A difference is considered significant when the adjusted p-value is below 0.05.

| Option | Default | Meaning |
|---|---|---|
| `--root` | required | Folder with the runs, `$OUT` |
| `--method` | `opda` | Folder name of the evaluated method |
| `--compare` | required | Folder names of the compared methods |
| `--scenes` | the seven scenes of the main comparison | Scenes of the test |
| `--metric` | `f1` | `f1`, `accuracy`, or `completeness` from `eth3d.json`, and `psnr`, `ssim`, or `lpips` from `images.json` |
| `--threshold` | 25 | Distance threshold in mm for `f1`, `accuracy`, and `completeness` |
| `--decrease` | off | Reports the decrease of the compared method with respect to the mean of the evaluated method |

The script prints one entry for each compared method.

| Field | Meaning |
|---|---|
| `percent` | Average relative difference in percent |
| `ci_low`, `ci_high` | Bounds of the 95% confidence interval in percent |
| `p` | Bootstrap p-value |
| `holm_p` | p-value adjusted with the Holm procedure |

For `lpips`, the script reports the relative decrease of the evaluated method.

### Main comparison

```bash
python $OPDA/scripts/significance.py --root $OUT --compare sparsesurf 3dgs 2dgs
python $OPDA/scripts/significance.py --root $OUT --compare sparsesurf 3dgs 2dgs --metric accuracy
python $OPDA/scripts/significance.py --root $OUT --compare sparsesurf 3dgs 2dgs --metric completeness
```

The first command tests the F-score of OPDA at 25 mm against the three baseline models on the seven scenes. The reported
values are listed below.

| Metric | Baseline model | Increase (%) | 95% confidence interval (%) | Adjusted p-value |
|---|---|---:|---|---|
| F-score | 3DGS | 221.9 | 139.9 to 338.4 | below 0.001 |
| F-score | 2DGS | 235.9 | 156.6 to 336.5 | below 0.001 |
| F-score | SparseSurf | 14.8 | 6.0 to 23.7 | 0.002 |
| Accuracy | 3DGS | 152.5 | 104.7 to 222.2 | below 0.001 |
| Accuracy | 2DGS | 157.3 | 112.6 to 208.9 | below 0.001 |
| Accuracy | SparseSurf | 10.7 | 0.7 to 19.0 | 0.036 |
| Completeness | 3DGS | 271.8 | 160.1 to 414.0 | below 0.001 |
| Completeness | 2DGS | 292.6 | 182.2 to 425.4 | below 0.001 |
| Completeness | SparseSurf | 17.6 | 9.0 to 27.9 | below 0.001 |

### Distance thresholds

```bash
for threshold in 2 5 10 20 25 50; do
  python $OPDA/scripts/significance.py --root $OUT --compare sparsesurf --threshold $threshold
done
```

| Distance threshold (mm) | 2 | 5 | 10 | 20 | 25 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| Mean F-score of SparseSurf | 0.017 | 0.092 | 0.207 | 0.346 | 0.385 | 0.476 |
| Mean F-score of OPDA | 0.020 | 0.106 | 0.240 | 0.399 | 0.443 | 0.548 |
| F-score increase (%) | 10.6 | 12.0 | 13.7 | 14.6 | 14.8 | 15.2 |
| Lower bound of the 95% confidence interval (%) | 2.0 | 2.2 | 4.4 | 5.6 | 6.0 | 7.3 |
| Upper bound of the 95% confidence interval (%) | 19.1 | 21.1 | 22.5 | 23.5 | 23.7 | 23.5 |

The F-score of OPDA over the seven scenes was significantly higher than that of SparseSurf at every distance threshold
from 2 to 50 mm.

### Ablation study

```bash
python $OPDA/scripts/significance.py --root $OUT --compare global --decrease
```

The command tests the F-score decrease of the configuration `global` with respect to OPDA at 25 mm. The configuration
attained a mean F-score of 0.414 over the seven scenes, compared with 0.443 for OPDA. The reported average decrease was
6.7%, with a 95% confidence interval from 2.0% to 11.8% and a p-value of 0.003.

### Image quality

```bash
for metric in psnr ssim lpips; do
  python $OPDA/scripts/significance.py --root $OUT --compare sparsesurf --metric $metric
done
```

The reported average increase of OPDA over SparseSurf was 2.2% in PSNR, with a 95% confidence interval from 0.4% to 4.4%,
and 2.3% in SSIM, with a 95% confidence interval from 0.3% to 4.8%. The LPIPS decreased by 3.2% on average, with a 95%
confidence interval from 0.3% to 6.7%.

### Held-out scenes

```bash
python $OPDA/scripts/significance.py --root $OUT --compare sparsesurf --scenes $HELDOUT
```

The settings of OPDA were fixed before the held-out scenes were evaluated. The options `--metric accuracy` and
`--metric completeness` give the tests of the other two metrics.

| Method | Kicker | Meadow | Playground | Relief | Relief 2 | Terrains | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| SparseSurf | 0.069 | 0.537 | 0.201 | 0.336 | 0.339 | 0.109 | 0.265 |
| OPDA | 0.126 | 0.578 | 0.233 | 0.405 | 0.419 | 0.236 | 0.333 |

The table lists the reported F-scores at 25 mm as means over three seeds. The average F-score increase was 44.4%, with a
95% confidence interval from 15.0% to 84.9%. The average accuracy increase was 39.4%, with a 95% confidence interval from
7.9% to 89.5%, and the average completeness increase was 42.8%, with a 95% confidence interval from 17.6% to 76.4%.

### 2DGS with the OPDA loss

```bash
python $OPDA/scripts/significance.py --root $OUT --method 2dgs_opda --compare 2dgs
```

The script pairs the runs by the seeds that are available for both configurations. For the facade, both configurations
are compared with the seeds 0 and 1.

| Method | Terrace | Pipes | Office | Courtyard | Electro | Facade | Delivery area | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2DGS | 0.239 | 0.201 | 0.134 | 0.186 | 0.062 | 0.181 | 0.047 | 0.150 |
| 2DGS with the OPDA loss | 0.329 | 0.291 | 0.219 | 0.227 | 0.071 | 0.206 | 0.071 | 0.202 |

The table lists the reported F-scores at 25 mm. The average F-score increase was 35.6%, with a 95% confidence interval
from 21.9% to 50.2%. The average accuracy increase was 34.2%, with a 95% confidence interval from 18.3% to 54.7%, and the
average completeness increase was 38.8%, with a 95% confidence interval from 20.4% to 59.0%.

## 7. Camera coverage

```bash
for scene in $SCENES; do
  python $OPDA/scripts/camera_coverage.py --scene $DATA/$scene --scan $ETH3D_ROOT/$scene --out coverage_$scene.json
done
```

The script counts the training cameras that observe each laser scan point, as described in [Method](method.md). It reads
the training cameras and the depth bounds from the prepared scene, and the laser scans from `dslr_scan_eval`.

| Option | Default | Meaning |
|---|---|---|
| `--scene` | required | Prepared scene folder |
| `--scan` | required | ETH3D scene folder with `dslr_scan_eval` |
| `--n_views` | 12 | Number of training photographs |
| `--device` | `cuda` | Device of the computation, `cuda` or `cpu` |
| `--out` | required | Output file |

| Field of the output file | Meaning |
|---|---|
| `observed_points` | Number of scan points observed by at least one training camera |
| `one`, `two`, `three_to_four`, `five_or_more` | Percentage of the observed reference surface seen by one, two, three to four, and five or more training cameras |
| `one_or_two` | Percentage of the observed reference surface seen by one or two training cameras |
| `rho3` | Coverage fraction \(\rho(3)\) |

The reported values for the seven scenes are listed below.

| Scene | 1 camera (%) | 2 cameras (%) | 3 to 4 cameras (%) | 5 or more cameras (%) | 1 or 2 cameras (%) | \(\rho(3)\) |
|---|---:|---:|---:|---:|---:|---:|
| Terrace | 2.0 | 6.1 | 83.2 | 8.8 | 8.0 | 0.931 |
| Pipes | 21.5 | 30.1 | 31.1 | 17.4 | 51.6 | 0.510 |
| Courtyard | 26.6 | 36.5 | 27.8 | 9.1 | 63.2 | 0.380 |
| Facade | 35.5 | 33.2 | 12.9 | 18.4 | 68.7 | 0.324 |
| Electro | 28.5 | 42.0 | 27.9 | 1.6 | 70.5 | 0.313 |
| Office | 51.8 | 27.5 | 11.9 | 8.8 | 79.4 | 0.226 |
| Delivery area | 58.9 | 29.0 | 12.1 | 0.0 | 87.9 | 0.139 |
