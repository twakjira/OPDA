# OPDA

OPDA (observation-partitioned depth anchoring) is a method for the surface reconstruction of built environments with
sparse-view Gaussian splatting. A few site photographs provide weak multi-view constraints, and monocular depth predictions
exhibit scale errors that vary between views. OPDA counts the training cameras that agree with the rendered depth of each
pixel. The scale of a monocular metric depth prediction is calibrated on the pixels with at least two agreeing cameras,
and the depth loss is restricted to the remaining pixels. OPDA is implemented with SparseSurf as the backbone.

![Architecture of OPDA](https://twakjira.github.io/OPDA/assets/fig_architecture.jpg)

## What the repository provides

The code is released in the repository [twakjira/OPDA](https://github.com/twakjira/OPDA). The documentation describes
the release.

| Item | Location | Description |
|---|---|---|
| OPDA module | `opda/anchoring.py` | Agreement count, observation partition, anchored scale fit, and depth loss |
| Training | `opda/train.py` | Optimization of SparseSurf with OPDA, run as `python -m opda.train` inside the patched SparseSurf code |
| Image quality | `opda/evaluate_images.py` | PSNR, SSIM, and LPIPS on the evaluation views |
| COLMAP readers | `opda/colmap.py` | Readers of the calibration files and the training cameras of a prepared scene |
| Data preparation | `scripts/prepare_eth3d.py` | Scene folders, training splits, and initial points from the ETH3D download |
| Depth prior | `scripts/precompute_depth.py` | Metric depth of Depth Anything 3 for the training photographs |
| Evaluation | `scripts/evaluate_eth3d.py` | Accuracy, completeness, and F-score against the ground truth laser scans |
| Camera coverage | `scripts/camera_coverage.py` | Number of training cameras that observe each laser scan point |
| Statistical tests | `scripts/significance.py` | Average relative differences with the hierarchical bootstrap and the Holm procedure |
| Patches | `patches/` | Changes to the SparseSurf, 2DGS, 3DGS, and ETH3D evaluation code |
| Training splits | `configs/splits.json` | Indices of the twelve training photographs of the 13 ETH3D scenes |
| Environments | `environment.yml`, `environment_depth.yml` | Conda environments for the reconstruction and for the depth prediction |

## Results

OPDA was evaluated against ground truth laser scans of seven ETH3D scenes with twelve training photographs each, without
similarity alignment. It attained a mean F-score of 0.443 at 25 mm, compared with 0.385 for SparseSurf, 0.159 for 3DGS,
and 0.150 for 2DGS. The average increase over SparseSurf was 14.8%, with a 95% confidence interval from 6.0% to 23.7%.
The F-score of OPDA was significantly higher than that of all three baseline models. Without the partition, the F-score
was 6.7% lower on average, with a 95% confidence interval from 2.0% to 11.8%. On six held-out ETH3D scenes, the average
increase over SparseSurf was 44.4%.

| Method | Terrace | Pipes | Office | Courtyard | Electro | Facade | Delivery area | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3DGS | 0.241 | 0.220 | 0.165 | 0.183 | 0.058 | 0.197 | 0.052 | 0.159 |
| 2DGS | 0.239 | 0.201 | 0.134 | 0.186 | 0.062 | 0.185 | 0.047 | 0.150 |
| SparseSurf | 0.634 | 0.511 | 0.325 | 0.396 | 0.298 | 0.339 | 0.190 | 0.385 |
| OPDA | 0.722 | 0.577 | 0.438 | 0.441 | 0.373 | 0.363 | 0.187 | 0.443 |

The values are F-scores at 25 mm, given as means over three seeds for every method. SparseSurf and OPDA were optimized
for 7,000 iterations, whereas 3DGS and 2DGS were optimized for their default 30,000 iterations.

## Where to start

- [Installation](installation.md) sets up the two environments, the upstream code, and the ETH3D evaluation program.
- [Quick start](quickstart.md) reconstructs the office scene and evaluates it against the ground truth laser scans.
- [Method](method.md) summarizes the agreement count, the observation partition, the scale fit, and the depth loss.
- [Reproducing the results](reproduce.md) lists the commands for the data, the four methods, the evaluation, and the statistical tests.
- [Python interface](api.md) documents the functions and classes of the package.
- [Data and released files](data.md) describes the data sources, the terms of use, and the file formats.

## License

The code builds on SparseSurf and 3D Gaussian splatting, and it is released under the Gaussian Splatting license in
`LICENSE.md` for research use. The ETH3D data, the Depth Anything 3 model, and the upstream code are distributed by
their authors under the terms listed in [Data and released files](data.md).

## Citation

```bibtex
@article{wakjira2026opda,
    title   = {Observation-partitioned depth anchoring for surface reconstruction
               of built environments with sparse-view Gaussian splatting},
    author  = {Wakjira, Tadesse G. and Goshu, Hana L.},
    journal = {Under Review},
    year    = {2026}
}
```

The project page is available at [twakjira.github.io/OPDA](https://twakjira.github.io/OPDA/).
