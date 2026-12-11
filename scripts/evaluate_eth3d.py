import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

TOLERANCES = (0.002, 0.005, 0.01, 0.02, 0.025, 0.05)
KEYS = {"Tolerances": "tolerances_m", "Completenesses": "completeness", "Accuracies": "accuracy", "F1-scores": "f1"}


def gaussian_centers(model_dir):
    plys = sorted(Path(model_dir).glob("point_cloud/iteration_*/point_cloud.ply"),
                  key=lambda p: int(p.parent.name.split("_")[1]))
    vertex = PlyData.read(str(plys[-1]))["vertex"]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], 1).astype(np.float32)
    return xyz[np.isfinite(xyz).all(1)]


def evaluate(model_dir, scan_dir, evaluator):
    xyz = gaussian_centers(model_dir)
    with tempfile.TemporaryDirectory() as tmp:
        cloud = Path(tmp) / "cloud.ply"
        vertices = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
        vertices["x"], vertices["y"], vertices["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(str(cloud))
        result = subprocess.run(
            [str(evaluator), "--reconstruction_ply_path", str(cloud),
             "--ground_truth_mlp_path", str(Path(scan_dir) / "dslr_scan_eval" / "scan_alignment.mlp"),
             "--tolerances", ",".join(f"{t:g}" for t in TOLERANCES)],
            capture_output=True, text=True, check=True)
    rows = {}
    for line in result.stdout.splitlines():
        key = line.split(":", 1)[0]
        if key in KEYS:
            rows[KEYS[key]] = [float(x) for x in line.split(":", 1)[1].split()]
    rows["points"] = int(len(xyz))
    (Path(model_dir) / "eth3d.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True, type=Path)
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--evaluator", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.model, args.scan, args.evaluator)
