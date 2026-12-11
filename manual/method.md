# Method

OPDA adds a depth loss to the SparseSurf objective. The scene is observed by \(N_v\) calibrated training cameras with
known poses, with \(N_v=12\) in this study. For camera \(c\), the rendered depth in meters is
\(\hat{d}_c\in\mathbb{R}^{H\times W}\), where \(H\times W\) is the image size in pixels. The set of valid pixels
\(\Omega_c\) contains the pixels with a rendered depth greater than \(10^{-3}\) m. The steps of OPDA are implemented in
the module `opda/anchoring.py`.

## Rendered depth

SparseSurf represents the scene with planar Gaussian primitives. The rendered depth is the depth at the intersection of
the camera ray through pixel \((u,v)\) with the blended plane of the primitives:

\[
\hat{d}_c(u,v)=\frac{\bar{\delta}_c(u,v)}{-\bar{\mathbf{n}}_c(u,v)^{\top}\mathbf{K}_c^{-1}\left[u,v,1\right]^{\top}},
\]

where \(\bar{\delta}_c\) is the blended plane distance, \(\bar{\mathbf{n}}_c\) is the blended normal, and
\(\mathbf{K}_c\) is the intrinsic matrix of camera \(c\). In the code, \(\hat{d}_c\) is the output `plane_depth` of the
SparseSurf renderer. The same rendered depth is used for the agreement count and for the depth loss.

## Agreement count

For each pixel \((u,v)\in\Omega_c\), the rendered depth is lifted to a scene point \(\mathbf{X}\), and \(\mathbf{X}\) is
projected into the other training cameras:

\[
\mathbf{X}=\mathbf{R}_c^{\top}\left(\mathbf{K}_c^{-1}\left[u,v,1\right]^{\top}\hat{d}_c(u,v)-\mathbf{t}_c\right),
\]

where \(\mathbf{R}_c\) is the rotation matrix from world to camera coordinates of camera \(c\), and \(\mathbf{t}_c\) is
the corresponding translation vector. The projection of a scene point into another training camera \(c'\) is denoted by
\(\pi_{c'}(\cdot)\), with \(z_{c'}(\cdot)\) denoting the depth in the frame of camera \(c'\). Camera \(c'\) belongs to the
set of valid cameras \(\mathcal{C}_c(u,v)\) when \(\mathbf{X}\) projects inside the image, with both \(z_{c'}(\mathbf{X})\)
and \(\hat{d}_{c'}(\pi_{c'}(\mathbf{X}))\) exceeding \(10^{-3}\) m. The agreement count is given by:

\[
a_c(u,v)=\sum_{c'\in\mathcal{C}_c(u,v)}\mathbb{I}\left[\left|\hat{d}_{c'}\left(\pi_{c'}(\mathbf{X})\right)-z_{c'}(\mathbf{X})\right|<\tau\left(z_{c'}(\mathbf{X})\right)\right],
\qquad
\tau(z)=\max\left(\tau_r z,\;\tau_a\right),
\]

where \(\mathbb{I}[\cdot]\) is the indicator function, \(\tau_r=0.02\) is the relative tolerance, and \(\tau_a=0.02\) m is
the minimum tolerance. The agreement count is computed from the reconstruction alone, without the laser scans and
without gradient propagation.

The function `agreement_count` implements this step. It reads the focal lengths and the principal point of each camera
with the function `intrinsics`, and it reads the rendered depth of camera \(c'\) at the pixel that contains the
projection of \(\mathbf{X}\).

## Anchor set and constrained set

The monocular prior is the nested model `DA3NESTED-GIANT-LARGE-1.1` of Depth Anything 3. The model predicts depth in meters
from the photograph and the calibrated focal lengths. For each training photograph, the metric depth map \(d_{m,c}\) is
predicted once before the optimization at a processing resolution of 504 pixels. The script `scripts/precompute_depth.py`
resamples the prediction to the size of the training photograph with bilinear interpolation and writes the depth map. The
method `DepthAnchoring.prior` loads the depth map of a camera.

The agreement count assigns each valid pixel to the anchor set \(\mathcal{A}_c\) or to the disjoint constrained set
\(\mathcal{S}_c\):

\[
\begin{aligned}
\mathcal{A}_c&=\left\{(u,v)\in\Omega_c:\;a_c(u,v)\geq a_{\min},\;d_{m,c}(u,v)>10^{-3}~\mathrm{m}\right\},\\
\mathcal{S}_c&=\left\{(u,v)\in\Omega_c:\;a_c(u,v)<a_{\min},\;d_{m,c}(u,v)>10^{-3}~\mathrm{m}\right\},
\end{aligned}
\]

where \(a_{\min}=2\) is the anchor threshold. Agreement with two other cameras ensures that each anchor pixel is observed
consistently from at least three camera positions. The method `DepthAnchoring.rebuild` forms both sets for every training
camera.

## Anchored scale fit

The anchor set determines the scale of the monocular prediction. The scale factor \(\sigma_c\) is the median ratio of the
rendered depth to the predicted depth over the anchor set:

\[
\sigma_c=\operatorname*{median}_{(u,v)\in\mathcal{A}_c}\frac{\hat{d}_c(u,v)}{d_{m,c}(u,v)}.
\]

The scale fit is accepted when the anchor set contains at least 256 pixels and the median relative residual of the scaled
prediction over the anchor pixels is at most 0.25. The residual of a pixel is the absolute difference between the scaled
prediction and the rendered depth, divided by the rendered depth. Otherwise, no pixels are assigned to the constrained
set of camera \(c\) until the next partition update. For an accepted fit, the anchored prior \(d_{p,c}\) is given by:

\[
d_{p,c}(u,v)=\mathrm{clip}\left(\sigma_c\,d_{m,c}(u,v),\;\frac{q_1}{\kappa},\;\kappa\,q_{99}\right),
\]

where \(q_k\) is the \(k\)th percentile of \(\hat{d}_c\) over \(\mathcal{A}_c\), and \(\kappa=2\) is the extrapolation
factor. The clipping limits the extrapolation of the scaled prediction beyond the range of the rendered depth over the
anchor set.

The method `DepthAnchoring.rebuild` computes the scale factor, the acceptance test, and the anchored prior. It stores the
anchored prior and the constrained set of every camera with an accepted fit.

## Depth loss

The OPDA loss is the mean relative error between the rendered depth and the anchored prior over the constrained set,
multiplied by the loss weight \(\lambda\):

\[
\mathcal{L}_{\mathrm{OPDA}}=
\begin{cases}
\displaystyle\frac{\lambda}{\left|\mathcal{S}_c\right|}\sum_{(u,v)\in\mathcal{S}_c}\frac{\left|\hat{d}_c(u,v)-d_{p,c}(u,v)\right|}{\max\left(d_{p,c}(u,v),\,10^{-3}~\mathrm{m}\right)}, & \left|\mathcal{S}_c\right|>0,\\[4pt]
0, & \left|\mathcal{S}_c\right|=0,
\end{cases}
\]

where \(\lambda=0.1\), and \(\left|\mathcal{S}_c\right|\) is the number of constrained pixels in camera \(c\). The total
loss of camera \(c\) is given by:

\[
\mathcal{L}_{\mathrm{total}}=\mathcal{L}_{\mathrm{backbone}}+\mathcal{L}_{\mathrm{OPDA}},
\]

where \(\mathcal{L}_{\mathrm{backbone}}\) is the SparseSurf objective of the same camera. The method `DepthAnchoring.loss`
returns \(\mathcal{L}_{\mathrm{OPDA}}\) for the selected camera, and `opda/train.py` adds it to the SparseSurf objective.
The OPDA loss adds no learnable parameters.

## Update schedule

Partition updates and depth supervision start at iteration \(n_0=500\). The partition and the scale fit are recomputed
every \(\Delta n=250\) iterations through iteration \(N=7{,}000\). The methods
`DepthAnchoring.active` and `DepthAnchoring.should_refresh` implement the schedule. The script `opda/train.py` follows
the steps below, where steps 2 to 5 are repeated for every iteration \(n=1,\dots,N\).

1. Initialize the scene parameters \(\Theta\) from the SfM points.
2. When \(n\geq n_0\) and \(n\) is a multiple of \(\Delta n\), render \(\hat{d}_c\) for every training camera
   without gradient propagation. Compute \(a_c\), form \(\mathcal{A}_c\) and \(\mathcal{S}_c\), and compute \(\sigma_c\)
   and \(d_{p,c}\). Set \(\mathcal{S}_c=\emptyset\) when the fit of camera \(c\) is not accepted.
3. Select a training camera \(c\) in random order without replacement, and render the image and \(\hat{d}_c\).
4. Compute \(\mathcal{L}_{\mathrm{total}}\), where \(\mathcal{L}_{\mathrm{OPDA}}=0\) for \(n<n_0\).
5. Densify and prune the primitives following the SparseSurf schedule, and update \(\Theta\) by gradient descent.

Between two updates, the OPDA loss of the selected camera is computed from the cached anchored prior on the constrained
set. Since the partition is recomputed during the optimization, pixels can be reassigned between the anchor set and the
constrained set as the reconstruction evolves.

With the option `--opda` of the patched 2DGS code, the same class is applied to the rendered depth of 2DGS, the output
`surf_depth` of its renderer. In this configuration, the partition and the scale fit are recomputed every 250 iterations
from iteration 500 through iteration 30,000.

## Settings

The settings are identical for all scenes.

| Component | Setting | Value | Name in the code |
|---|---|---|---|
| Agreement across views | Training cameras \(N_v\) | 12 | `--n_views` |
| | Relative tolerance \(\tau_r\) | 0.02 | `rel_tol` of `agreement_count` |
| | Minimum tolerance \(\tau_a\) | 0.02 m | `abs_tol` of `agreement_count` |
| Monocular prior | Model | Depth Anything 3, nested model `DA3NESTED-GIANT-LARGE-1.1` | `MODEL` in `scripts/precompute_depth.py` |
| | Processing resolution | 504 pixels | Default of the Depth Anything 3 interface |
| | Resampling to the training resolution | Bilinear interpolation | `scripts/precompute_depth.py` |
| | Minimum predicted depth | \(10^{-3}\) m | `DepthAnchoring.rebuild` |
| Partition | Anchor threshold \(a_{\min}\) | 2 | `min_agree` |
| Scale fit | Scale estimator | Median ratio over \(\mathcal{A}_c\) | `DepthAnchoring.rebuild` |
| | Minimum number of anchor pixels | 256 | `min_anchor_pixels` |
| | Maximum median relative residual | 0.25 | `max_anchor_residual` |
| | Extrapolation factor \(\kappa\) | 2 | `max_depth_ratio` |
| Depth loss | Loss weight \(\lambda\) | 0.1 | `weight` |
| | Supervision start \(n_0\) | Iteration 500 | `start_iter` |
| Optimization | Partition update interval \(\Delta n\) | 250 iterations | `refresh` |
| | Number of training iterations \(N\) | 7,000 | `--iterations` |

## Camera coverage

The camera coverage of the reference surface characterizes the acquisition geometry independently of the reconstruction.
For each laser scan point \(\mathbf{g}\), the observation count \(\nu(\mathbf{g})\) is the number of training cameras
that observe the point:

\[
\nu(\mathbf{g})=\sum_{c\in\mathcal{C}(\mathbf{g})}\mathbb{I}\left[\left|z_c(\mathbf{g})-Z_c\left(\pi_c(\mathbf{g})\right)\right|<\tau_{\mathrm{cov}}\left(z_c(\mathbf{g})\right)\right],
\qquad
\tau_{\mathrm{cov}}(z)=\max\left(0.01z,\;0.03~\mathrm{m}\right),
\]

where \(\mathcal{C}(\mathbf{g})\) contains the training cameras with \(\mathbf{g}\) projected inside the image at a depth
within the depth range of the camera, and \(Z_c\) is the scan depth buffer of camera \(c\). The depth range of a camera is
bounded by 0.9 times the 1st percentile and 1.1 times the 99th percentile of the depth over the SfM points of the ETH3D
calibration observed in the photograph. The scan depth buffer is rasterized at a maximum image dimension of 1,600 pixels,
and each pixel stores the smallest depth among the scan points that project into the pixel. Scan points observed by at
least one training camera form the observed reference surface. The coverage fraction is given by:

\[
\rho(k)=\frac{\left|\left\{\mathbf{g}\in\mathcal{G}_q:\;\min_{\mathbf{g}'\in\mathcal{O}_k}\left\|\mathbf{g}-\mathbf{g}'\right\|\leq 25~\mathrm{mm}\right\}\right|}{\left|\mathcal{G}_q\right|},
\]

where \(\mathcal{O}_k\) contains the scan points observed by at least \(k\) cameras. The set \(\mathcal{G}_q\) contains
at most 2,000,000 points sampled uniformly at random without replacement from the observed reference surface with
random seed 0. The script `scripts/camera_coverage.py` computes the observation count with the function
`observation_counts` and \(\rho(3)\) with the function `coverage_fraction`.
