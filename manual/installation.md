# Installation

## Requirements

- Linux with conda and git. The experiments used Python 3.10, PyTorch 2.7.1, CUDA 12.8, and COLMAP 3.9.1.
- A CUDA GPU for the depth prediction, the training, and the image quality evaluation. The data preparation, the evaluation
  against the ground truth laser scans, and the statistical tests run on the CPU. The camera coverage script uses the GPU
  by default and accepts `--device cpu`.
- COLMAP, available as the command `colmap`. COLMAP is not part of the conda environments.
- The CUDA toolkit for the compilation of the rasterizers of SparseSurf, 2DGS, and 3DGS.
- A C++ compiler with C++17 support, CMake, Boost, Eigen3, and PCL 1.7 or later for the ETH3D evaluation program.
- The programs `wget` and `7z` for the download and the extraction of the ETH3D archives.

## Environments

```bash
git clone https://github.com/twakjira/OPDA.git
cd OPDA
conda env create -f environment.yml
conda env create -f environment_depth.yml
```

| Environment | File | Use | Main packages |
|---|---|---|---|
| `opda` | `environment.yml` | Data preparation, training, evaluation, camera coverage, and statistical tests | Python 3.10, PyTorch 2.7.1 for CUDA 12.8, torchvision 0.22.1, NumPy 2.2.6 |
| `opda_depth` | `environment_depth.yml` | Depth prediction with Depth Anything 3 | Python 3.10, PyTorch 2.7.1 for CUDA 12.8, xformers 0.0.31.post1, NumPy 1.26.4, Depth Anything 3 at commit `3d835ec` |

The package `opda` is used from the source folder without installation. The folder of the repository is added to
`PYTHONPATH` in every shell, in both environments.

```bash
export PYTHONPATH=/path/to/OPDA
```

## Upstream code

OPDA runs inside the SparseSurf code, and the baseline models are run with the code released by their authors. Each
patch applies to one commit of the upstream repository.

| Code | Repository | Commit | Patch |
|---|---|---|---|
| SparseSurf | [miya-oi/SparseSurf](https://github.com/miya-oi/SparseSurf) | `6f2c23c` | `patches/sparsesurf.patch` |
| 2DGS | [hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting) | `335ad61` | `patches/2dgs.patch` |
| 3DGS | [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) | `54c035f` | `patches/3dgs.patch` |
| ETH3D evaluation | [ETH3D/multi-view-evaluation](https://github.com/ETH3D/multi-view-evaluation) | `0daa4f4` | `patches/eth3d_evaluation.patch` |
| Depth Anything 3 | [ByteDance-Seed/depth-anything-3](https://github.com/ByteDance-Seed/depth-anything-3) | `3d835ec` | None, installed by `environment_depth.yml` |

The patches make the following changes.

| Patch | Changes |
|---|---|
| `sparsesurf.patch` | Principal point of the ETH3D calibration in the cameras and the rendered depth, training and evaluation views from `split_<n_views>.json`, feature maps at the image size of the scene, random seed, loading of the FoundationStereo checkpoint with PyTorch 2.7.1, and scaled dot product attention in the DINOv2 layers of FoundationStereo |
| `2dgs.patch` | Option `--n_views` for the training split and the initial points, principal point of the ETH3D calibration, option `--seed`, option `--opda` for the OPDA loss, and reading of the matplotlib canvas with `buffer_rgba` |
| `3dgs.patch` | Option `--n_views` for the training split and the initial points, principal point of the ETH3D calibration, and option `--seed` |
| `eth3d_evaluation.patch` | PCL components `common`, `io`, `search`, and `kdtree`, and the C++17 standard |

The three reconstruction codes are set up in the environment `opda`.

```bash
conda activate opda

git clone https://github.com/miya-oi/SparseSurf.git
cd SparseSurf
git checkout 6f2c23c
git apply /path/to/OPDA/patches/sparsesurf.patch
pip install -e submodules/simple-knn
pip install -e submodules/diff-plane-rasterization
cd ..

git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git
cd 2d-gaussian-splatting
git checkout 335ad61
git submodule update --init --recursive
git apply /path/to/OPDA/patches/2dgs.patch
pip install submodules/simple-knn submodules/diff-surfel-rasterization
cd ..

git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
cd gaussian-splatting
git checkout 54c035f
git submodule update --init --recursive
git apply /path/to/OPDA/patches/3dgs.patch
pip install submodules/simple-knn submodules/diff-gaussian-rasterization submodules/fused-ssim
cd ..
```

The `pip install` lines build the rasterizers listed in the environment file of each repository. The patched 2DGS code
imports the package `opda` through `PYTHONPATH`.

SparseSurf computes stereo depth with FoundationStereo and requires its checkpoint. The default of SparseSurf is the model
folder `23-51-11`, downloaded from the links in the
[FoundationStereo repository](https://github.com/NVlabs/FoundationStereo). The path of the checkpoint file is set in the
shell or passed to the training with `--foundation_stereo_ckpt`. The file `cfg.yaml` of the model folder is read from the
folder of the checkpoint.

```bash
export FOUNDATION_STEREO_CKPT=/path/to/23-51-11/model_best_bp2.pth
```

The FoundationStereo code of SparseSurf builds its DINOv2 encoder with `torch.hub.load` from the local folder given by
the environment variable `DINOV2_LOCAL_HUB` when this folder exists. Without this variable, `torch.hub.load` takes the
repository `facebookresearch/dinov2` from GitHub, and network access is needed unless the torch hub cache already holds
the repository.

## ETH3D evaluation program

```bash
git clone https://github.com/ETH3D/multi-view-evaluation.git
cd multi-view-evaluation
git checkout 0daa4f4
git apply /path/to/OPDA/patches/eth3d_evaluation.patch
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make
```

The build creates the executable `multi-view-evaluation/build/ETH3DMultiViewEvaluation`, passed to
`scripts/evaluate_eth3d.py` with `--evaluator`. When Boost, Eigen3, and PCL are installed in a separate prefix, for
instance a conda environment with the packages `pcl`, `libboost-devel`, and `eigen` of the channel `conda-forge`, the
prefix is passed with `-DCMAKE_PREFIX_PATH=/path/to/prefix`. CMake 4 requires the additional option
`-DCMAKE_POLICY_VERSION_MINIMUM=3.5`.

## Check the installation

```bash
conda activate opda
export PYTHONPATH=/path/to/OPDA
python -c "import opda; print(opda.__all__)"
colmap -h
/path/to/multi-view-evaluation/build/ETH3DMultiViewEvaluation
cd /path/to/SparseSurf
python -m opda.train --help

conda activate opda_depth
python /path/to/OPDA/scripts/precompute_depth.py --help
```

The first command prints `['DepthAnchoring', 'agreement_count', 'intrinsics']`. COLMAP prints its version in the first
line, and the evaluation program prints a usage example when it is started without arguments. The help of
`python -m opda.train` lists the options of SparseSurf with the option `--method {sparsesurf,opda,global}`. The last
command prints the options of the depth prediction.

## Folder layout

```text
OPDA/
  opda/
    anchoring.py          agreement count, observation partition, scale fit, and depth loss
    train.py              optimization of SparseSurf with OPDA
    evaluate_images.py    image quality on the evaluation views
    colmap.py             readers of the COLMAP text files
  scripts/
    prepare_eth3d.py      scene folders, training splits, and initial points
    precompute_depth.py   metric depth of Depth Anything 3
    evaluate_eth3d.py     evaluation against the ground truth laser scans
    camera_coverage.py    camera coverage of the laser scan points
    significance.py       hierarchical bootstrap and Holm procedure
  patches/                changes to SparseSurf, 2DGS, 3DGS, and the ETH3D evaluation program
  configs/splits.json     training photographs of the 13 scenes
  environment.yml         environment opda
  environment_depth.yml   environment opda_depth
  docs/                   project page and built manual
  manual/                 sources of this manual
  mkdocs.yml              configuration of the manual
  LICENSE.md
  README.md
```

The upstream code, the ETH3D download, the prepared scenes, and the trained models are kept in folders outside the
repository. Their paths are passed to the commands.
