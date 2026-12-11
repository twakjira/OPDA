import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def intrinsics(camera):
    width, height = int(camera.image_width), int(camera.image_height)
    fx = getattr(camera, "Fx", None)
    if fx is not None:
        return float(fx), float(camera.Fy), float(camera.Cx), float(camera.Cy), width, height
    fx = width / (2.0 * math.tan(float(camera.FoVx) * 0.5))
    fy = height / (2.0 * math.tan(float(camera.FoVy) * 0.5))
    cx = width * float(getattr(camera, "cx_ratio", 0.5))
    cy = height * float(getattr(camera, "cy_ratio", 0.5))
    return fx, fy, cx, cy, width, height


@torch.no_grad()
def agreement_count(depth, camera, others, other_depths, rel_tol=0.02, abs_tol=0.02):
    height, width = depth.shape
    device = depth.device
    fx, fy, cx, cy, _, _ = intrinsics(camera)
    ys, xs = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                            torch.arange(width, device=device, dtype=torch.float32),
                            indexing="ij")
    x_cam = (xs - cx) * depth / fx
    y_cam = (ys - cy) * depth / fy
    points = torch.stack([x_cam, y_cam, depth], dim=-1).reshape(-1, 3)
    rotation = torch.as_tensor(camera.R, dtype=torch.float32, device=device)
    translation = torch.as_tensor(camera.T, dtype=torch.float32, device=device)
    points = (points - translation) @ rotation.T

    count = torch.zeros(height * width, dtype=torch.int16, device=device)
    for other, other_depth in zip(others, other_depths):
        ofx, ofy, ocx, ocy, other_width, other_height = intrinsics(other)
        other_rotation = torch.as_tensor(other.R, dtype=torch.float32, device=device)
        other_translation = torch.as_tensor(other.T, dtype=torch.float32, device=device)
        projected = points @ other_rotation + other_translation
        z = projected[:, 2]
        inside = z > 1e-3
        safe_z = torch.where(inside, z, torch.ones_like(z))
        u = ofx * projected[:, 0] / safe_z + ocx
        v = ofy * projected[:, 1] / safe_z + ocy
        inside &= (u >= 0) & (u < other_width) & (v >= 0) & (v < other_height)
        if not bool(inside.any()):
            continue
        iu = u.clamp(0, other_width - 1).long()
        iv = v.clamp(0, other_height - 1).long()
        rendered = other_depth[iv.clamp(0, other_depth.shape[0] - 1),
                               iu.clamp(0, other_depth.shape[1] - 1)]
        tolerance = torch.clamp(rel_tol * z, min=abs_tol)
        count += (inside & (rendered > 1e-3) & ((rendered - z).abs() < tolerance)).to(torch.int16)
    return count.reshape(height, width)


class DepthAnchoring:

    def __init__(self, scene_dir, prior_folder="metric_depth", weight=0.1, min_agree=2,
                 start_iter=500, refresh=250, max_depth_ratio=2.0, max_anchor_residual=0.25,
                 min_anchor_pixels=256, fit_set="anchor", supervise_set="constrained"):
        if fit_set not in ("anchor", "valid"):
            raise ValueError(fit_set)
        if supervise_set not in ("constrained", "valid"):
            raise ValueError(supervise_set)
        self.prior_dir = Path(scene_dir) / prior_folder
        self.weight = weight
        self.min_agree = min_agree
        self.start_iter = start_iter
        self.refresh = refresh
        self.max_depth_ratio = max_depth_ratio
        self.max_anchor_residual = max_anchor_residual
        self.min_anchor_pixels = min_anchor_pixels
        self.fit_set = fit_set
        self.supervise_set = supervise_set
        self._prior = {}
        self._target = {}
        self.stats = {}

    def active(self, iteration):
        return iteration >= self.start_iter

    def should_refresh(self, iteration):
        return self.active(iteration) and iteration % self.refresh == 0

    def prior(self, camera, device):
        name = camera.image_name
        if name not in self._prior:
            self._prior[name] = None
            for stem in (Path(name).stem, name):
                path = self.prior_dir / f"{stem}.npy"
                if path.exists():
                    self._prior[name] = torch.from_numpy(np.load(path)).float().to(device)
                    break
        return self._prior[name]

    @torch.no_grad()
    def rebuild(self, cameras, rendered_depths):
        self._target.clear()
        anchor_pixels = 0
        for i, (camera, depth) in enumerate(zip(cameras, rendered_depths)):
            prior = self.prior(camera, depth.device)
            if prior is None:
                continue
            if prior.shape != depth.shape:
                prior = F.interpolate(prior[None, None], size=depth.shape, mode="bilinear",
                                      align_corners=False)[0, 0]
            others = [c for j, c in enumerate(cameras) if j != i]
            other_depths = [d for j, d in enumerate(rendered_depths) if j != i]
            agree = agreement_count(depth, camera, others, other_depths)
            valid = depth > 1e-3
            anchor = valid if self.fit_set == "valid" else valid & (agree >= self.min_agree)
            if int(anchor.sum()) < self.min_anchor_pixels:
                continue
            usable = anchor & torch.isfinite(prior) & prior.gt(1e-3)
            if int(usable.sum()) < self.min_anchor_pixels:
                continue
            anchor_depth = depth[usable]
            scale = torch.median(anchor_depth / prior[usable])
            predicted = scale * prior
            residual = ((predicted[usable] - anchor_depth).abs()
                        / anchor_depth.clamp_min(1e-3)).median()
            if float(residual) > self.max_anchor_residual:
                continue
            low = float(torch.quantile(anchor_depth, 0.01)) / self.max_depth_ratio
            high = float(torch.quantile(anchor_depth, 0.99)) * self.max_depth_ratio
            target = predicted.clamp(low, high)
            supervised = valid & torch.isfinite(target) & torch.isfinite(prior) & prior.gt(1e-3)
            if self.supervise_set == "constrained":
                supervised = supervised & (agree < self.min_agree)
            self._target[camera.image_name] = (target, supervised)
            anchor_pixels += int(anchor.sum())
        self.stats = dict(views=len(self._target), anchor_pixels=anchor_pixels,
                          supervised_pixels=sum(int(s.sum()) for _, s in self._target.values()))
        return self.stats

    def loss(self, camera, rendered_depth):
        entry = self._target.get(camera.image_name)
        if entry is None:
            return rendered_depth.sum() * 0.0
        target, supervised = entry
        if not bool(supervised.any()):
            return rendered_depth.sum() * 0.0
        reference = target[supervised]
        error = (rendered_depth[supervised] - reference).abs() / reference.clamp_min(1e-3)
        return self.weight * error.mean()
