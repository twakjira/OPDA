import json
from pathlib import Path

import numpy as np


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_images_txt(path):
    images, lines = [], Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        p = s.split()
        images.append((int(p[0]), np.array(list(map(float, p[1:5]))),
                       np.array(list(map(float, p[5:8]))), int(p[8]), p[9]))
        i += 2
    return images


def read_cameras_txt(path):
    cameras = {}
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        cameras[int(p[0])] = dict(model=p[1], width=int(p[2]), height=int(p[3]),
                                  params=np.array(list(map(float, p[4:]))))
    return cameras


def read_points3d_txt(path):
    xyz, tracks = [], []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        xyz.append([float(p[1]), float(p[2]), float(p[3])])
        tracks.append(np.array(list(map(int, p[8::2]))))
    return np.asarray(xyz, dtype=np.float64), tracks


def training_cameras(scene_dir, n_views):
    scene_dir = Path(scene_dir)
    split = json.loads((scene_dir / f"split_{n_views}.json").read_text())
    cameras = read_cameras_txt(scene_dir / "sparse" / "0" / "cameras.txt")
    images = read_images_txt(scene_dir / "sparse" / "0" / "images.txt")
    bounds = np.load(scene_dir / "poses_bounds.npy")
    out = []
    for k in split["train"][:n_views]:
        _, q, t, cid, name = images[k]
        c = cameras[cid]
        fx, fy, cx, cy = c["params"][:4]
        out.append(dict(name=Path(name).stem, R=qvec2rotmat(q), t=t, fx=fx, fy=fy, cx=cx, cy=cy,
                        width=c["width"], height=c["height"],
                        near=float(bounds[k, -2]), far=float(bounds[k, -1])))
    return out
