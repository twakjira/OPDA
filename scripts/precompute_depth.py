import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from depth_anything_3.api import DepthAnything3
from PIL import Image

from opda.colmap import read_cameras_txt, read_images_txt

MODEL = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"


@torch.no_grad()
def precompute(model, scene_dir, n_views):
    split = json.loads((scene_dir / f"split_{n_views}.json").read_text())
    cameras = read_cameras_txt(scene_dir / "sparse" / "0" / "cameras.txt")
    images = read_images_txt(scene_dir / "sparse" / "0" / "images.txt")
    out = scene_dir / "metric_depth"
    out.mkdir(exist_ok=True)
    for k in split["train"][:n_views]:
        _, _, _, cid, name = images[k]
        path = scene_dir / "images_numbered" / name
        width, height = Image.open(path).size
        camera = cameras[cid]
        sx, sy = width / camera["width"], height / camera["height"]
        fx, fy, cx, cy = camera["params"][:4]
        K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]], dtype=np.float32)
        prediction = model.inference([str(path)], intrinsics=K[None])
        depth = torch.from_numpy(np.ascontiguousarray(prediction.depth[0])).float()[None, None]
        depth = F.interpolate(depth, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        np.save(out / f"{Path(name).stem}.npy", depth.numpy().astype(np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes", nargs="+", type=Path)
    parser.add_argument("--n_views", type=int, default=12)
    args = parser.parse_args()
    model = DepthAnything3.from_pretrained(MODEL).to("cuda").eval()
    for scene_dir in args.scenes:
        precompute(model, scene_dir, args.n_views)
