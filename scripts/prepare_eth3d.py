import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from opda.colmap import qvec2rotmat, read_cameras_txt, read_images_txt, read_points3d_txt

SPLITS = Path(__file__).resolve().parents[1] / "configs" / "splits.json"
THETA0_DEG = 5.0
SIGMA1 = 1.0
SIGMA2 = 10.0


def view_scores(images, xyz, tracks):
    position = {im[0]: k for k, im in enumerate(images)}
    centers = np.stack([-qvec2rotmat(q).T @ t for _, q, t, _, _ in images])
    score = np.zeros((len(images), len(images)))
    for point, track in zip(xyz, tracks):
        seen = [position[i] for i in track if i in position]
        if len(seen) < 2:
            continue
        rays = centers[seen] - point
        rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-12
        angle = np.degrees(np.arccos(np.clip(rays @ rays.T, -1.0, 1.0)))
        d = angle - THETA0_DEG
        g = np.exp(-(d ** 2) / (2 * np.where(d <= 0, SIGMA1, SIGMA2) ** 2))
        np.fill_diagonal(g, 0.0)
        score[np.ix_(seen, seen)] += g
    return score


def depth_bounds(images, xyz, tracks, pad=(0.9, 1.1)):
    position = {im[0]: k for k, im in enumerate(images)}
    per_view = [[] for _ in images]
    for point, track in zip(xyz, tracks):
        for i in track:
            if i in position:
                per_view[position[i]].append(point)
    bounds = np.zeros((len(images), 2))
    for k, (_, q, t, _, _) in enumerate(images):
        z = (np.asarray(per_view[k]) @ qvec2rotmat(q).T + t)[:, 2] if per_view[k] else np.zeros(0)
        z = z[z > 0]
        bounds[k] = (0.1, 100.0) if z.size == 0 else (np.percentile(z, 1) * pad[0], np.percentile(z, 99) * pad[1])
    return bounds


def poses_bounds(images, cameras, bounds):
    rows = []
    for (_, q, t, cid, _), b in zip(images, bounds):
        R = qvec2rotmat(q)
        c2w = np.concatenate([R.T, (-R.T @ t)[:, None]], axis=1)[:, [1, 0, 2, 3]]
        c2w[:, 1] *= -1
        camera = cameras[cid]
        hwf = np.array([camera["height"], camera["width"], float(camera["params"][0])])[:, None]
        rows.append(np.concatenate([np.concatenate([c2w, hwf], 1).ravel(), b]))
    return np.stack(rows)


def write_pairs(path, score, n_src=10):
    lines = [str(len(score))]
    for k in range(len(score)):
        order = [j for j in np.argsort(-score[k]) if j != k][:n_src]
        lines.append(str(k))
        lines.append(f"{len(order)} " + " ".join(f"{j} {score[k, j]:.6f}" for j in order))
    Path(path).write_text("\n".join(lines) + "\n")


def triangulate(scene_dir, image_dir, train, names, images, cameras, name_map):
    sources = {nm: image_dir / name_map[nm] for nm in names}
    sizes = {}
    for nm, (_, _, _, cid, _) in zip(names, images):
        sizes.setdefault(cid, Image.open(sources[nm]).size)
    max_side = max(max(s) for s in sizes.values())
    with tempfile.TemporaryDirectory(dir=scene_dir) as tmp:
        work = Path(tmp)
        subset = work / "images"
        model_in = work / "model_in"
        model_out = work / "model_out"
        for folder in (subset, model_in, model_out):
            folder.mkdir()
        for k in train:
            (subset / f"{names[k]}.jpg").symlink_to(sources[names[k]])
        with open(model_in / "cameras.txt", "w") as f:
            f.write("# Camera list\n")
            for cid, c in cameras.items():
                w, h = sizes[cid]
                sx, sy = w / c["width"], h / c["height"]
                fx, fy, cx, cy = c["params"][:4]
                f.write(f"{cid} PINHOLE {w} {h} " + " ".join(f"{v:.10f}" for v in (fx * sx, fy * sy, cx * sx, cy * sy)) + "\n")
        with open(model_in / "images.txt", "w") as f:
            f.write("# Image list\n")
            for k, (iid, q, t, cid, _) in enumerate(images):
                if k in train:
                    f.write(f"{iid} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {cid} {names[k]}.jpg\n\n")
        (model_in / "points3D.txt").write_text("")
        database = work / "database.db"
        commands = [
            ["colmap", "feature_extractor", "--database_path", database, "--image_path", subset,
             "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "0",
             "--SiftExtraction.use_gpu", "0", "--SiftExtraction.max_image_size", str(max_side),
             "--SiftExtraction.max_num_features", "16384"],
            ["colmap", "exhaustive_matcher", "--database_path", database,
             "--SiftMatching.use_gpu", "0", "--SiftMatching.max_num_matches", "32768"],
            ["colmap", "point_triangulator", "--database_path", database, "--image_path", subset,
             "--input_path", model_in, "--output_path", model_out,
             "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
             "--Mapper.ba_refine_extra_params", "0"],
            ["colmap", "model_converter", "--input_path", model_out, "--output_path", model_out,
             "--output_type", "TXT"],
        ]
        for command in commands:
            subprocess.run([str(c) for c in command], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        xyz, rgb = [], []
        for line in (model_out / "points3D.txt").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                p = line.split()
                xyz.append([float(p[1]), float(p[2]), float(p[3])])
                rgb.append([int(p[4]), int(p[5]), int(p[6])])
    xyz, rgb = np.asarray(xyz, dtype=np.float64), np.asarray(rgb, dtype=np.uint8)
    vertices = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"),
                                         ("nz", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertices["x"], vertices["y"], vertices["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertices["nx"] = vertices["ny"] = vertices["nz"] = 0.0
    vertices["red"], vertices["green"], vertices["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    out = Path(scene_dir) / f"{len(train)}_views" / "dense" / "fused.ply"
    out.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(out))


def prepare(scene, eth3d_root, out_root, split, downscale):
    calibration = eth3d_root / scene / "dslr_calibration_undistorted"
    image_dir = eth3d_root / scene / "images" / "dslr_images_undistorted"
    scene_dir = out_root / scene
    sparse = scene_dir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    for name in ("cameras.txt", "points3D.txt"):
        shutil.copy(calibration / name, sparse / name)
    images = read_images_txt(calibration / "images.txt")
    cameras = read_cameras_txt(calibration / "cameras.txt")
    xyz, tracks = read_points3d_txt(calibration / "points3D.txt")
    images = [images[k] for k in sorted(range(len(images)), key=lambda k: Path(images[k][4]).name)]
    names = [f"{k:08d}" for k in range(len(images))]
    name_map = {nm: Path(im[4]).name for nm, im in zip(names, images)}

    numbered = scene_dir / "images_numbered"
    numbered.mkdir(exist_ok=True)
    for nm in names:
        image = Image.open(image_dir / name_map[nm])
        size = (round(image.size[0] / downscale), round(image.size[1] / downscale))
        image.resize(size, Image.LANCZOS).save(numbered / f"{nm}.jpg", quality=97)
    (scene_dir / "name_map.json").write_text(json.dumps(name_map, indent=2))
    with open(sparse / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        for nm, (iid, q, t, cid, _) in zip(names, images):
            f.write(f"{iid} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {cid} {nm}.jpg\n\n")

    write_pairs(scene_dir / "pair.txt", view_scores(images, xyz, tracks))
    np.save(scene_dir / "poses_bounds.npy", poses_bounds(images, cameras, depth_bounds(images, xyz, tracks)))

    if [name_map[names[k]] for k in split["train"]] != split["train_images"]:
        raise ValueError(scene)
    train = split["train"]
    test = [i for i in range(len(images)) if i not in train]
    (scene_dir / f"split_{len(train)}.json").write_text(json.dumps(dict(train=train, test=test, names=names), indent=2))
    triangulate(scene_dir, image_dir, train, names, images, cameras, name_map)


if __name__ == "__main__":
    splits = json.loads(SPLITS.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--eth3d", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenes", nargs="+", default=list(splits))
    parser.add_argument("--downscale", type=int, default=4)
    args = parser.parse_args()
    for scene in args.scenes:
        prepare(scene, args.eth3d, args.out, splits[scene], args.downscale)
