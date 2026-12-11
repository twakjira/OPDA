# Python interface

The package `opda` is imported from the source folder after the repository is added to `PYTHONPATH` (see
[Installation](installation.md)). The package requires PyTorch and NumPy. The names `DepthAnchoring`, `agreement_count`,
and `intrinsics` of `opda.anchoring` are also available from the package `opda`.

## Camera objects

The functions of `opda.anchoring` read the attributes below from a camera object. The camera classes of SparseSurf and
2DGS provide them after the patches are applied.

| Attribute | Content |
|---|---|
| `image_name` | Name of the photograph, selecting the file of the depth prior |
| `image_width`, `image_height` | Image size in pixels |
| `R` | Rotation matrix of size 3 by 3, the transpose of the rotation from world to camera coordinates |
| `T` | Translation vector from world to camera coordinates |
| `Fx`, `Fy`, `Cx`, `Cy` | Focal lengths and principal point in pixels |
| `FoVx`, `FoVy` | Fields of view in radians, used when `Fx` is not available |
| `cx_ratio`, `cy_ratio` | Principal point divided by the image width and height, used with the fields of view, with 0.5 when not available |

## opda.anchoring.intrinsics

```python
intrinsics(camera)
```

Returns the tuple `(fx, fy, cx, cy, width, height)` of a camera object, with the focal lengths and the principal point in
pixels.

## opda.anchoring.agreement_count

```python
agreement_count(depth, camera, others, other_depths, rel_tol=0.02, abs_tol=0.02)
```

Counts for each pixel the other cameras that agree with the rendered depth (see [Method](method.md)).

| Argument | Default | Meaning |
|---|---|---|
| `depth` | required | Rendered depth of the camera in meters, a tensor of shape `(H, W)` |
| `camera` | required | Camera object of the rendered depth |
| `others` | required | List of the other training cameras |
| `other_depths` | required | List of the rendered depths of the other cameras, in the order of `others` |
| `rel_tol` | 0.02 | Relative tolerance \(\tau_r\) |
| `abs_tol` | 0.02 | Minimum tolerance \(\tau_a\) in meters |

The output is a tensor of shape `(H, W)` and type `torch.int16` on the device of `depth`. The function runs without
gradient propagation.

## opda.anchoring.DepthAnchoring

```python
DepthAnchoring(scene_dir, prior_folder="metric_depth", weight=0.1, min_agree=2, start_iter=500, refresh=250,
               max_depth_ratio=2.0, max_anchor_residual=0.25, min_anchor_pixels=256, fit_set="anchor",
               supervise_set="constrained")
```

Holds the observation partition, the anchored prior, and the depth loss of the training cameras of one scene.

| Argument | Default | Meaning |
|---|---|---|
| `scene_dir` | required | Prepared scene folder |
| `prior_folder` | `metric_depth` | Folder of the depth prior files inside the scene folder |
| `weight` | 0.1 | Loss weight \(\lambda\) |
| `min_agree` | 2 | Anchor threshold \(a_{\min}\) |
| `start_iter` | 500 | First iteration of the partition updates and the depth loss |
| `refresh` | 250 | Partition update interval in iterations |
| `max_depth_ratio` | 2.0 | Extrapolation factor \(\kappa\) |
| `max_anchor_residual` | 0.25 | Maximum median relative residual of an accepted scale fit |
| `min_anchor_pixels` | 256 | Minimum number of pixels of an accepted scale fit |
| `fit_set` | `anchor` | Pixels of the scale fit, `anchor` for the anchor set or `valid` for all valid pixels |
| `supervise_set` | `constrained` | Pixels of the depth loss, `constrained` for the constrained set or `valid` for all valid pixels |

Other values of `fit_set` and `supervise_set` raise a `ValueError`. The command `python -m opda.train` creates the class
with the default values for `--method opda` and with `fit_set="valid"` and `supervise_set="valid"` for `--method global`.

| Method | Output |
|---|---|
| `active(iteration)` | `True` from iteration `start_iter` |
| `should_refresh(iteration)` | `True` when `active(iteration)` holds and the iteration is a multiple of `refresh` |
| `prior(camera, device)` | Depth prior of the camera as a tensor on `device`, or `None` when the file does not exist |
| `rebuild(cameras, rendered_depths)` | Dictionary `stats` after the update of the partition and the anchored prior of every camera |
| `loss(camera, rendered_depth)` | OPDA loss of the camera as a scalar tensor |

`prior` reads the file `<scene_dir>/<prior_folder>/<name>.npy`, where `<name>` is `image_name` with or without the file
extension, and keeps the depth map in memory.

`rebuild` takes the list of the training cameras and the list of their rendered depths, each a tensor of shape `(H, W)`
in meters. It runs without gradient propagation and replaces the stored anchored prior and constrained set of every
camera. A depth prior with a different size is resampled to the size of the rendered depth with bilinear interpolation.
A camera without a depth prior or without an accepted scale fit receives no depth loss until the next call. The output is
also stored in the attribute `stats`.

| Field of `stats` | Meaning |
|---|---|
| `views` | Number of cameras with an accepted scale fit |
| `anchor_pixels` | Number of pixels of the fit set over these cameras |
| `supervised_pixels` | Number of pixels that receive the depth loss over these cameras |

`loss` takes the rendered depth of the selected camera with gradient propagation. The output is zero when the camera has
no accepted scale fit or no supervised pixel.

## Use in a training loop

```python
import torch
from opda import DepthAnchoring

anchoring = DepthAnchoring(scene_dir)

for iteration in range(1, iterations + 1):
    if anchoring.should_refresh(iteration):
        with torch.no_grad():
            depths = [render_depth(camera) for camera in train_cameras]
        anchoring.rebuild(train_cameras, depths)

    camera = select_camera()
    depth = render_depth(camera)
    loss = backbone_loss(camera)
    if anchoring.active(iteration):
        loss = loss + anchoring.loss(camera, depth)
    loss.backward()
```

The names `render_depth`, `select_camera`, and `backbone_loss` stand for the renderer, the camera selection, and the
objective of the host code. The file `opda/train.py` and the patch of 2DGS contain the two complete integrations.

## opda.colmap

The module reads the text files of a COLMAP model.

```python
qvec2rotmat(q)
```

Converts a quaternion `(w, x, y, z)` to a rotation matrix of size 3 by 3.

```python
read_images_txt(path)
```

Reads `images.txt`. The output is a list with one tuple `(image_id, qvec, tvec, camera_id, name)` for each image in the
order of the file, where `qvec` and `tvec` are arrays with the rotation quaternion and the translation from world to
camera coordinates.

```python
read_cameras_txt(path)
```

Reads `cameras.txt`. The output is a dictionary from the camera identifier to a dictionary with the fields `model`,
`width`, `height`, and `params`.

```python
read_points3d_txt(path)
```

Reads `points3D.txt`. The output is the pair `(xyz, tracks)`, where `xyz` is an array of shape `(N, 3)` with the point
coordinates, and `tracks` is a list with the identifiers of the images that observe each point.

```python
training_cameras(scene_dir, n_views)
```

Lists the training cameras of a prepared scene from `split_<n_views>.json`, `sparse/0/cameras.txt`,
`sparse/0/images.txt`, and `poses_bounds.npy`. Each entry is a dictionary with the fields below.

| Field | Meaning |
|---|---|
| `name` | Numbered name of the photograph without the file extension |
| `R`, `t` | Rotation matrix and translation vector from world to camera coordinates |
| `fx`, `fy`, `cx`, `cy` | Focal lengths and principal point of the ETH3D calibration in pixels |
| `width`, `height` | Image size of the ETH3D calibration in pixels |
| `near`, `far` | Depth bounds of the camera in meters |
