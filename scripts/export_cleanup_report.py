"""Verify every reported mask and create a self-contained local comparison viewer."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conformal_explainer import ConformalImageExplainer
from conformal_explainer.regions import component_areas


def encode(array):
    return base64.b64encode(zlib.compress(array.tobytes(), 6)).decode("ascii")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=48, help="Number of test examples to embed")
    args = parser.parse_args()
    root = args.output_dir
    cfg = json.loads((root / "protocol.json").read_text())
    source = args.cache_dir / "test"
    stats = json.loads((ROOT / "outputs/imagenette_stats_stretch.json").read_text())
    split = json.loads((ROOT / "outputs/imagenette_split.json").read_text())
    n = min(cfg["test_size"], args.limit)
    if n < 1:
        parser.error("--limit must be positive")

    def load(stem):
        return np.load(source / (stem + ".npy"), mmap_mode="r")

    x = load("images")[:n].astype(np.float32).transpose(0, 2, 3, 1)
    rgb = np.rint(np.clip(x * stats["std"] + stats["mean"], 0, 1) * 255).astype("uint8")
    preds = load("predictions")
    segments = load("segmentations_normalized")
    metrics = read(root / "results.csv")
    details = read(root / "per_image.csv")
    payload = {
        "config": cfg,
        "images": [encode(im) for im in rgb],
        "width": x.shape[2],
        "height": x.shape[1],
        "labels": [split["class_names"][int(c)][0] for c in preds[:n]],
        "indices": split["test_indices"][:n],
        "rows": [],
    }
    if len(metrics) != 2 * len(cfg["explainers"]) * len(cfg["methods"]):
        raise ValueError("Wait for all paired runs before exporting")
    for r in metrics:
        name, method, mode = r["explainer"], r["method"], r["mode"]
        maps = load(cfg["explainers"][name])
        rows = [e for e in details if (e["explainer"], e["method"], e["mode"]) == (name, method, mode)]
        if len(rows) != cfg["test_size"] or sum(int(e["fidelity"]) for e in rows) != int(r["successes"]):
            raise ValueError("Incomplete per-image results")
        model = ConformalImageExplainer(
            method,
            min_component_size=int(r["min_size"]),
            smooth_sigma=float(r["smooth_sigma"]),
            rho=cfg["rho"],
            quantile_mode="paper",
        )
        model.set_calibration_scores([float(r["threshold"])])
        samples = []
        for start in range(0, len(maps), 32):
            sl = slice(start, start + 32)
            masks = model.masks(maps[sl], segmentations=segments[sl])
            for i, mask in enumerate(masks, start):
                row = rows[i]
                areas = component_areas(mask)
                if (
                    i != int(row["test_index"])
                    or len(areas) != int(row["components"])
                    or (areas < model.min_component_size).any()
                    or not np.isclose(mask.mean(), float(row["area"]))
                    or int(preds[i]) != int(row["original"])
                    or int(row["fidelity"]) != int(row["original"] == row["masked"])
                ):
                    raise ValueError(f"Mismatch in {name}, {method}, {mode}, item {i}")
                if i < n:
                    samples.append(
                        [encode(np.packbits(mask)), len(areas), float(row["area"]), int(row["fidelity"])]
                    )
        payload["rows"].append({"stats": r, "samples": samples})
    html = Path(__file__).with_name("cleanup_viewer.html").read_text(encoding="utf-8")
    packed = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (root / "RegionCleanup.html").write_text(html.replace("__STUDY_DATA__", packed), encoding="utf-8")
    print(f"Checked {len(details)} masks, embedded {n} test images.")


if __name__ == "__main__":
    main()
