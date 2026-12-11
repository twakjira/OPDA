# Data and released files

## Sources

| Source | Use | Terms |
|---|---|---|
| [ETH3D high-resolution multi-view benchmark](https://www.eth3d.net/datasets) | Photographs, camera calibration, and ground truth laser scans of 13 scenes | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License |
| Depth Anything 3 model [DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | Monocular metric depth prior | CC BY-NC 4.0 |
| [Depth Anything 3](https://github.com/ByteDance-Seed/depth-anything-3) code | Interface of the depth prediction | Apache License 2.0 |
| [SparseSurf](https://github.com/miya-oi/SparseSurf) code | Backbone of OPDA and baseline model | Gaussian Splatting license |
| [2DGS](https://github.com/hbb1/2d-gaussian-splatting) code | Baseline model and second backbone of the OPDA loss | Gaussian Splatting license |
| [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) code | Baseline model | Gaussian Splatting license |
| [ETH3D evaluation program](https://github.com/ETH3D/multi-view-evaluation) | Accuracy, completeness, and F-score against the laser scans | BSD license |
| [FoundationStereo](https://github.com/NVlabs/FoundationStereo) model | Stereo depth of the SparseSurf objective | Terms of the file `LICENSE` in its repository |
| [COLMAP](https://colmap.github.io/) | Triangulation of the initial points | New BSD license |

The terms of the ETH3D data are stated on the [ETH3D website](https://www.eth3d.net/), and the terms of the Depth
Anything 3 model are stated on its model card. The terms of each code are stated in the license file of its repository
at the commit listed in [Installation](installation.md), and the terms of COLMAP on its
[license page](https://colmap.github.io/license.html). The Gaussian Splatting license permits research and evaluation
use, and the licenses of the ETH3D data and the Depth Anything 3 model are restricted to noncommercial use.

The ETH3D data, the pretrained models, and the upstream code are not redistributed. The repository contains the patches,
and the data and the code are obtained from the sources above. The code of this repository is released under the
Gaussian Splatting license in `LICENSE.md` for research use.

## configs/splits.json

The file has one entry for each of the 13 scenes, with the folder name of the scene as the key.

| Field | Meaning |
|---|---|
| `photographs` | Number of photographs of the scene |
| `train` | Indices of the twelve training photographs in the list of photographs sorted by file name, counted from 0 |
| `train_images` | ETH3D file names of the training photographs in the order of `train` |

```json
"office": {
  "photographs": 26,
  "train": [0, 2, 5, 7, 9, 11, 14, 16, 18, 20, 23, 25],
  "train_images": ["DSC_0219.JPG", "DSC_0221.JPG", "DSC_0228.JPG", "DSC_0230.JPG", "DSC_0235.JPG", "DSC_0237.JPG",
                   "DSC_0240.JPG", "DSC_0242.JPG", "DSC_0248.JPG", "DSC_0250.JPG", "DSC_0253.JPG", "DSC_0255.JPG"]
}
```

All remaining photographs of a scene are evaluation views.

## ETH3D scene folder

The scripts read the folders below from the two archives of a scene, `<scene>_dslr_undistorted.7z` and
`<scene>_dslr_scan_eval.7z`.

| Folder | Content | Read by |
|---|---|---|
| `<scene>/dslr_calibration_undistorted` | `cameras.txt`, `images.txt`, and `points3D.txt` of the ETH3D calibration | `scripts/prepare_eth3d.py` |
| `<scene>/images/dslr_images_undistorted` | Undistorted photographs | `scripts/prepare_eth3d.py` |
| `<scene>/dslr_scan_eval` | Laser scans as PLY files with their poses in `scan_alignment.mlp` | `scripts/evaluate_eth3d.py`, `scripts/camera_coverage.py` |

## Prepared scene folder

The script `scripts/prepare_eth3d.py` writes one folder for each scene.

| File | Content |
|---|---|
| `images_numbered/<name>.jpg` | All photographs of the scene, sorted by file name, numbered from `00000000`, and downsampled by the factor of `--downscale` |
| `name_map.json` | Dictionary from the numbered name to the ETH3D file name |
| `sparse/0/cameras.txt` | Camera intrinsics of the ETH3D calibration at the original image size |
| `sparse/0/images.txt` | Camera poses of all photographs with the numbered file names |
| `sparse/0/points3D.txt` | SfM points of the ETH3D calibration |
| `pair.txt` | For each photograph, its index followed by the number of source views with the index and the score of each source view, with at most ten source views |
| `poses_bounds.npy` | Array with one row of 17 values for each photograph: the camera pose with the image height, the image width, and the focal length, followed by the near and far depth bounds |
| `split_12.json` | `train` with the indices of the training photographs, `test` with the indices of the evaluation views, and `names` with the numbered names of all photographs |
| `12_views/dense/fused.ply` | Initial points triangulated from the twelve training photographs, with the vertex properties `x`, `y`, `z`, `nx`, `ny`, `nz`, `red`, `green`, and `blue` |

The depth bounds of a photograph are 0.9 times the 1st percentile and 1.1 times the 99th percentile of the depth over
the SfM points of the ETH3D calibration observed in the photograph. The source views of `pair.txt` are ranked by the
angles between the viewing rays of the SfM points shared by two photographs.

## Depth prior files

The script `scripts/precompute_depth.py` writes one file for each training photograph.

| File | Content |
|---|---|
| `metric_depth/<name>.npy` | Metric depth of Depth Anything 3 in meters, an array of type `float32` with the height and width of the numbered photograph |

## Run folder

The command `python -m opda.train` writes the files below to the folder given by `-m`. The evaluation scripts add their
results to the same folder.

| File | Written by | Content |
|---|---|---|
| `cfg_args` | `opda.train` | Options of the run, read by `opda.evaluate_images` |
| `cameras.json` | `opda.train` | Cameras of the scene |
| `input.ply` | `opda.train` | Copy of the initial points |
| `log_images/<iteration>.jpg` | `opda.train` | Image grid of one training view, written every 500 iterations, with the photograph, the rendered image, the rendered depth, the normals, and further maps |
| `point_cloud/iteration_<n>/point_cloud.ply` | `opda.train` | Gaussian primitives at the final iteration and at the iterations of `--save_iterations` |
| `eth3d.json` | `scripts/evaluate_eth3d.py` | Evaluation against the ground truth laser scans |
| `images.json` | `opda.evaluate_images` | Image quality on the evaluation views |

The codes of 3DGS and 2DGS write `point_cloud/iteration_<n>/point_cloud.ply` in the same layout, and
`scripts/evaluate_eth3d.py` reads this file.

## eth3d.json

| Field | Meaning |
|---|---|
| `tolerances_m` | Distance thresholds in meters: 0.002, 0.005, 0.01, 0.02, 0.025, and 0.05 |
| `completeness` | Completeness at each distance threshold |
| `accuracy` | Accuracy at each distance threshold |
| `f1` | F-score at each distance threshold |
| `points` | Number of Gaussian centers with finite coordinates passed to the evaluation program |

## images.json

| Field | Meaning |
|---|---|
| `views` | Number of evaluation views |
| `psnr` | Mean PSNR over the evaluation views in dB |
| `ssim` | Mean SSIM over the evaluation views |
| `lpips` | Mean LPIPS over the evaluation views with the VGG network |

## Camera coverage file

The script `scripts/camera_coverage.py` writes one JSON file to the path given by `--out`.

| Field | Meaning |
|---|---|
| `observed_points` | Number of laser scan points observed by at least one training camera |
| `one` | Percentage of the observed reference surface seen by one training camera |
| `two` | Percentage seen by two training cameras |
| `three_to_four` | Percentage seen by three or four training cameras |
| `five_or_more` | Percentage seen by five or more training cameras |
| `one_or_two` | Percentage seen by one or two training cameras |
| `rho3` | Coverage fraction \(\rho(3)\), between 0 and 1 |

## Output of the statistical tests

The script `scripts/significance.py` prints a JSON dictionary with one entry for each method of `--compare`. The output
is redirected to a file when it is kept.

| Field | Meaning |
|---|---|
| `percent` | Average relative difference in percent |
| `ci_low` | 2.5th percentile of the bootstrap replicates |
| `ci_high` | 97.5th percentile of the bootstrap replicates |
| `p` | Bootstrap p-value |
| `holm_p` | p-value adjusted with the Holm procedure over the methods of `--compare` |
