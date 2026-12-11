<div align="center">

# OPDA

---

### OPDA: Observation Partitioned Depth Anchoring for Surface Reconstruction of Built Environments with Sparse View Gaussian Splatting

<a href="https://twakjira.github.io/OPDA/" target="_blank" rel="noopener noreferrer"><img alt="Project page" src="https://img.shields.io/badge/PROJECT-PAGE-blue?style=for-the-badge"></a>
<a href="#" target="_blank" rel="noopener noreferrer"><img alt="Paper" src="https://img.shields.io/badge/PAPER-UNDER%20REVIEW-red?style=for-the-badge"></a>
<a href="#data"><img alt="Data" src="https://img.shields.io/badge/DATA-PUBLIC-brightgreen?style=for-the-badge"></a>
<a href="https://twakjira.github.io/OPDA/manual/" target="_blank" rel="noopener noreferrer"><img alt="Docs" src="https://img.shields.io/badge/DOCS-MANUAL-orange?style=for-the-badge"></a>

<a href="https://www.ai4riselab.com" target="_blank" rel="noopener noreferrer">Tadesse G. Wakjira</a>, <a href="https://hanagoshu.com" target="_blank" rel="noopener noreferrer">Hana L. Goshu</a>

*Under Review*

</div>

---

## Overview

Site photographs rarely show a surface from more than a few positions, and a monocular depth
prior calibrated on every pixel is biased by geometry that few cameras observe. OPDA counts the
training cameras that agree with the rendered depth of each pixel. Pixels with at least two
agreeing cameras calibrate the scale of a monocular metric depth prediction, and the depth loss
acts only on the remaining pixels. OPDA runs inside the SparseSurf objective.

<div align="center">
<img alt="OPDA architecture" src="docs/assets/fig_architecture.jpg" width="820">
</div>

Against ground truth laser scans of seven ETH3D scenes with twelve training photographs each, OPDA
attains a significantly higher F score at 25 mm than 3DGS, 2DGS and SparseSurf, 14.8% above
SparseSurf on average over the seven scenes, with a 95% confidence interval from 6.0% to 23.7%.
Without the partition, the F score is 6.7% lower on average, with a 95% confidence interval from
2.0% to 11.8%.

Further results are on the
<a href="https://twakjira.github.io/OPDA/" target="_blank" rel="noopener noreferrer">project page</a>.

## Code

| Folder | Contents |
|---|---|
| `opda/` | OPDA module, training script and image quality evaluation |
| `scripts/` | ETH3D data preparation, depth prediction, evaluation against the laser scans, camera coverage and statistical tests |
| `patches/` | Changes to the SparseSurf, 2DGS, 3DGS and ETH3D evaluation code |
| `configs/splits.json` | Indices of the twelve training photographs of the 13 scenes |

The <a href="https://twakjira.github.io/OPDA/manual/" target="_blank" rel="noopener noreferrer">documentation</a> describes the installation, the method and the reproduction of the results.

The patches apply to the following versions.

| Code | Repository | Commit |
|---|---|---|
| SparseSurf | <a href="https://github.com/miya-oi/SparseSurf" target="_blank" rel="noopener noreferrer">miya-oi/SparseSurf</a> | `6f2c23c` |
| 2DGS | <a href="https://github.com/hbb1/2d-gaussian-splatting" target="_blank" rel="noopener noreferrer">hbb1/2d-gaussian-splatting</a> | `335ad61` |
| 3DGS | <a href="https://github.com/graphdeco-inria/gaussian-splatting" target="_blank" rel="noopener noreferrer">graphdeco-inria/gaussian-splatting</a> | `54c035f` |
| ETH3D evaluation | <a href="https://github.com/ETH3D/multi-view-evaluation" target="_blank" rel="noopener noreferrer">ETH3D/multi-view-evaluation</a> | `0daa4f4` |
| Depth Anything 3 | <a href="https://github.com/ByteDance-Seed/depth-anything-3" target="_blank" rel="noopener noreferrer">ByteDance-Seed/depth-anything-3</a> | `3d835ec` |

## Usage

The environments are defined in `environment.yml` and `environment_depth.yml`, with Python 3.10, PyTorch 2.7.1 and CUDA 12.8. COLMAP 3.9.1, the rasterizer extensions of SparseSurf and the FoundationStereo checkpoint are installed separately, as described in the documentation.

```
export PYTHONPATH=/path/to/OPDA

python scripts/prepare_eth3d.py --eth3d ETH3D_ROOT --out DATA
python scripts/precompute_depth.py DATA/office

git clone https://github.com/miya-oi/SparseSurf.git
cd SparseSurf
git checkout 6f2c23c
git apply /path/to/OPDA/patches/sparsesurf.patch
python -m opda.train -s DATA/office -m OUT/office/opda/seed0 --images images_numbered \
    --resolution 1 --n_views 12 --eval --method opda --seed 0 --quiet
python -m opda.evaluate_images -m OUT/office/opda/seed0

python /path/to/OPDA/scripts/evaluate_eth3d.py -m OUT/office/opda/seed0 --scan ETH3D_ROOT/office \
    --evaluator multi-view-evaluation/build/ETH3DMultiViewEvaluation
python /path/to/OPDA/scripts/camera_coverage.py --scene DATA/office --scan ETH3D_ROOT/office --out coverage_office.json
python /path/to/OPDA/scripts/significance.py --root OUT --compare sparsesurf 3dgs 2dgs
```

The option `--method` takes `opda`, `sparsesurf` or `global`, where `global` fits the scale and applies the depth loss on all valid pixels. Depth prediction runs in the `opda_depth` environment. For 2DGS and 3DGS, apply `patches/2dgs.patch` or `patches/3dgs.patch` and train with `--n_views 12 --seed 0`, adding `--opda` for 2DGS with the OPDA loss. Runs are stored as `OUT/<scene>/<method>/seed<r>`.

## Method components

| | Element |
|---|---|
| M1 | Agreement across views, from the reprojection of each rendered depth into the other training cameras |
| M2 | Observation partition into an anchor set with at least two agreeing cameras and a disjoint constrained set |
| M3 | Anchored calibration of Depth Anything 3 metric depth by the median depth ratio on the anchor set |
| M4 | Relative depth loss on the constrained set alone |
| M5 | Refresh of the partition and the fit every 250 iterations inside the SparseSurf objective |
| M6 | Camera coverage of the reference surface, from the training cameras that see each laser scan point |

## Results

F score at 25 mm against ground truth laser scans, without similarity alignment.

| Method | Terrace | Pipes | Office | Courtyard | Electro | Facade | Delivery | Mean |
|---|---|---|---|---|---|---|---|---|
| 3DGS | 0.241 | 0.220 | 0.165 | 0.183 | 0.058 | 0.197 | 0.052 | 0.159 |
| 2DGS | 0.239 | 0.201 | 0.134 | 0.186 | 0.062 | 0.185 | 0.047 | 0.150 |
| SparseSurf | 0.634 | 0.511 | 0.325 | 0.396 | 0.298 | 0.339 | 0.190 | 0.385 |
| OPDA | 0.722 | 0.577 | 0.438 | 0.441 | 0.373 | 0.363 | 0.187 | 0.443 |

Means over three seeds for every method, with 3DGS and 2DGS at their default 30,000 iterations.

F score at 25 mm on six held-out ETH3D scenes, with the settings of OPDA fixed before these scenes were evaluated.

| Method | Kicker | Meadow | Playground | Relief | Relief 2 | Terrains | Mean |
|---|---|---|---|---|---|---|---|
| SparseSurf | 0.069 | 0.537 | 0.201 | 0.336 | 0.339 | 0.109 | 0.265 |
| OPDA | 0.126 | 0.578 | 0.233 | 0.405 | 0.419 | 0.236 | 0.333 |

Means over three seeds. Average increase 44.4%.

F score at 25 mm of 2DGS with the OPDA loss on the seven scenes.

| Method | Terrace | Pipes | Office | Courtyard | Electro | Facade | Delivery | Mean |
|---|---|---|---|---|---|---|---|---|
| 2DGS | 0.239 | 0.201 | 0.134 | 0.186 | 0.062 | 0.181 | 0.047 | 0.150 |
| 2DGS with the OPDA loss | 0.329 | 0.291 | 0.219 | 0.227 | 0.071 | 0.206 | 0.071 | 0.202 |

Means over three seeds, with seeds 0 and 1 for the facade in both rows. Average increase 35.6%.

## Data

| Source | Use |
|---|---|
| <a href="https://www.eth3d.net/datasets" target="_blank" rel="noopener noreferrer">ETH3D high resolution multiview benchmark</a> | Photographs, camera calibration and ground truth laser scans of 13 scenes, seven in the main comparison and six held out |

## License

The code builds on SparseSurf and 3D Gaussian splatting, and it is released under the Gaussian Splatting license in `LICENSE.md` for research use.

## Citation

```
@article{wakjira2026opda,
    title   = {OPDA: Observation partitioned depth anchoring for surface reconstruction
               of built environments with sparse view Gaussian splatting},
    author  = {Wakjira, Tadesse G. and Goshu, Hana L.},
    journal = {Under Review},
    year    = {2026}
}
```

## Authors

<strong><a href="https://www.ai4riselab.com" target="_blank" rel="noopener noreferrer">Tadesse G. Wakjira</a></strong>, AI4RISE Lab

<strong><a href="https://hanagoshu.com" target="_blank" rel="noopener noreferrer">Hana L. Goshu</a></strong> (<a href="https://github.com/HanaLebeta" target="_blank" rel="noopener noreferrer">@HanaLebeta</a>)

## Development

Developed by <a href="https://www.ai4riselab.com" target="_blank" rel="noopener noreferrer">AI4RISE Lab</a>
