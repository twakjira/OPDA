import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree

from opda.colmap import training_cameras

MAX_QUERIES = 2_000_000
TOLERANCE_MM = 25.0


def load_scans(scan_dir):
    scan_dir = Path(scan_dir) / "dslr_scan_eval"
    transforms = {}
    for mesh in ET.parse(str(scan_dir / "scan_alignment.mlp")).getroot().iter("MLMesh"):
        matrix = mesh.find("MLMatrix44")
        if matrix is not None and matrix.text:
            values = [float(x) for x in re.split(r"\s+", matrix.text.strip()) if x]
            transforms[mesh.get("filename") or mesh.get("label")] = np.asarray(values).reshape(4, 4)
    parts = []
    for path in sorted(scan_dir.glob("*.ply")):
        vertex = PlyData.read(str(path))["vertex"]
        xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        T = transforms[path.name]
        parts.append(xyz @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32))
    return np.concatenate(parts, axis=0).astype(np.float32)


@torch.no_grad()
def observation_counts(points, cameras, device, rel_tol=0.01, abs_tol=0.03, max_side=1600, chunk=8_000_000):
    n = points.shape[0]
    count = torch.zeros(n, dtype=torch.int16, device=device)
    for cam in cameras:
        R = torch.as_tensor(cam["R"], dtype=torch.float32, device=device)
        t = torch.as_tensor(cam["t"], dtype=torch.float32, device=device)
        W, H = int(cam["width"]), int(cam["height"])
        fx, fy, cx, cy = (float(cam[k]) for k in ("fx", "fy", "cx", "cy"))
        s = min(1.0, max_side / max(W, H))
        if s < 1.0:
            W, H = max(1, int(round(W * s))), max(1, int(round(H * s)))
            fx, fy, cx, cy = fx * s, fy * s, cx * s, cy * s
        zbuffer = torch.full((H * W,), float("inf"), device=device)
        for i in range(0, n, chunk):
            X = points[i:i + chunk] @ R.T + t
            z = X[:, 2]
            ok = z > 1e-3
            u = (fx * X[:, 0] / z.clamp_min(1e-6) + cx).round().long()
            v = (fy * X[:, 1] / z.clamp_min(1e-6) + cy).round().long()
            ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if bool(ok.any()):
                zbuffer.scatter_reduce_(0, v[ok] * W + u[ok], z[ok], reduce="amin", include_self=True)
        for i in range(0, n, chunk):
            X = points[i:i + chunk] @ R.T + t
            z = X[:, 2]
            ok = (z > 1e-3) & (z > cam["near"]) & (z < cam["far"])
            u = (fx * X[:, 0] / z.clamp_min(1e-6) + cx).round().long()
            v = (fy * X[:, 1] / z.clamp_min(1e-6) + cy).round().long()
            ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not bool(ok.any()):
                continue
            front = zbuffer[v.clamp(0, H - 1) * W + u.clamp(0, W - 1)]
            tolerance = torch.clamp(rel_tol * z, min=abs_tol)
            count[i:i + chunk] += (ok & ((z - front).abs() < tolerance)).to(torch.int16)
    return count.cpu().numpy()


def coverage_fraction(points, count, k):
    observed = points[count >= 1]
    queries = np.arange(len(observed))
    if len(observed) > MAX_QUERIES:
        queries = np.sort(np.random.default_rng(0).choice(len(observed), MAX_QUERIES, replace=False))
    distance, _ = cKDTree(points[count >= k]).query(observed[queries], k=1, workers=-1)
    return float((distance * 1000.0 <= TOLERANCE_MM).mean())


def coverage(scene_dir, scan_dir, n_views, device):
    points = load_scans(scan_dir)
    count = observation_counts(torch.from_numpy(points).to(device), training_cameras(scene_dir, n_views), device)
    seen = int((count >= 1).sum())
    return dict(
        observed_points=seen,
        one=100.0 * int((count == 1).sum()) / seen,
        two=100.0 * int((count == 2).sum()) / seen,
        three_to_four=100.0 * int(((count == 3) | (count == 4)).sum()) / seen,
        five_or_more=100.0 * int((count >= 5).sum()) / seen,
        one_or_two=100.0 * int(((count == 1) | (count == 2)).sum()) / seen,
        rho3=coverage_fraction(points, count, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--n_views", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(coverage(args.scene, args.scan, args.n_views, args.device), indent=2))
