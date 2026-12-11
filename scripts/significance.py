import argparse
import json
from pathlib import Path

import numpy as np

SCENES = ["terrace", "pipes", "office", "courtyard", "electro", "facade", "delivery_area"]
REPLICATES = 20000
GEOMETRY = ("f1", "accuracy", "completeness")
IMAGES = ("psnr", "ssim", "lpips")


def scores(root, scene, method, metric, threshold):
    out = {}
    for run in sorted((root / scene / method).glob("seed*")):
        if metric in GEOMETRY:
            data = json.loads((run / "eth3d.json").read_text())
            index = [round(t * 1000) for t in data["tolerances_m"]].index(threshold)
            out[run.name] = data[metric][index]
        else:
            out[run.name] = json.loads((run / "images.json").read_text())[metric]
    return out


def relative_differences(root, scenes, method, other, metric, threshold, decrease):
    differences = []
    for scene in scenes:
        a = scores(root, scene, method, metric, threshold)
        b = scores(root, scene, other, metric, threshold)
        seeds = sorted(set(a) & set(b))
        a = np.asarray([a[s] for s in seeds])
        b = np.asarray([b[s] for s in seeds])
        if decrease:
            differences.append(100.0 * (a - b) / a.mean())
        elif metric == "lpips":
            differences.append(100.0 * (b - a) / b.mean())
        else:
            differences.append(100.0 * (a - b) / b.mean())
    return differences


def bootstrap(differences, seed=0):
    rng = np.random.default_rng(seed)
    replicates = np.empty(REPLICATES)
    for b in range(REPLICATES):
        drawn = rng.integers(0, len(differences), len(differences))
        replicates[b] = np.mean([differences[i][rng.integers(0, len(differences[i]), len(differences[i]))].mean()
                                 for i in drawn])
    estimate = float(np.mean([d.mean() for d in differences]))
    p = max(2.0 * min(np.mean(replicates <= 0), np.mean(replicates >= 0)), 1.0 / REPLICATES)
    return dict(percent=estimate, ci_low=float(np.percentile(replicates, 2.5)),
                ci_high=float(np.percentile(replicates, 97.5)), p=float(p))


def holm(results):
    order = sorted(results, key=lambda name: results[name]["p"])
    running = 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * results[name]["p"]))
        results[name]["holm_p"] = running
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--method", default="opda")
    parser.add_argument("--compare", nargs="+", required=True)
    parser.add_argument("--scenes", nargs="+", default=SCENES)
    parser.add_argument("--metric", choices=GEOMETRY + IMAGES, default="f1")
    parser.add_argument("--threshold", type=int, default=25)
    parser.add_argument("--decrease", action="store_true")
    args = parser.parse_args()
    results = {other: bootstrap(relative_differences(args.root, args.scenes, args.method, other, args.metric,
                                                     args.threshold, args.decrease))
               for other in args.compare}
    print(json.dumps(holm(results), indent=2))
