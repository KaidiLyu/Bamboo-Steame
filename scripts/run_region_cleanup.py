"""Compare original vs spatially cleaned masks on a common Imagenette cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_cached_conformal_experiments import load_model, load_split, predictor_for

from conformal_explainer import ConformalImageExplainer
from conformal_explainer.regions import component_areas

METHODS = ("pixelwise", "superpixel", "scaled", "summed")
QUICK = (99, 95, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs/imagenette_resnet50_stretch/best.pt"
    )
    p.add_argument("--fastshap", default="fastshap_original_stretch", help="FastSHAP cache stem")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=48)
    p.add_argument("--min-size", type=int, default=64)
    p.add_argument("--smooth-sigma", type=float, default=2.0)
    p.add_argument("--quick", action="store_true", help="Use 13 candidate percentiles instead of 99.")
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = p.parse_args()
    if Path(args.fastshap).name != args.fastshap or not args.fastshap:
        p.error("--fastshap must be a cache stem")
    if (
        args.min_size < 2
        or not 0 <= args.smooth_sigma < np.inf
        or min(args.batch_size, args.chunk_size) < 1
    ):
        p.error("Use positive batch and chunk sizes, min-size >= 2, and finite nonnegative smoothing.")
    if not 0 < args.confidence < 1:
        p.error("confidence must lie in (0,1)")
    return args


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def protocol(args):
    explainers = {
        "Saliency": "saliency",
        "Input×Gradient": "input_x_gradient",
        "GradientSHAP": "gradient_shap_captum_default_stretch",
        "KernelSHAP": "kernel_shap_elements_n25_stretch",
        "FastSHAP": args.fastshap,
    }
    cfg = {
        "explainers": explainers,
        "methods": args.methods,
        "confidence": args.confidence,
        "min_size": args.min_size,
        "smooth_sigma": args.smooth_sigma,
        "connectivity": 8,
        "percentiles": list(QUICK if args.quick else range(99, 0, -1)),
        "quantile_mode": "paper",
        "rho": 100,
        "baseline": 0.0,
        "device": args.device,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "checkpoint_sha256": digest(args.checkpoint),
        "cache_sha256": {},
        "versions": {k: version(k) for k in ("torch", "torchvision", "numpy", "scipy", "scikit-image")},
        "code": {
            p.name: digest(p)
            for p in (
                ROOT / "src/conformal_explainer/core.py",
                ROOT / "src/conformal_explainer/regions.py",
                Path(__file__),
            )
        },
    }
    for split in ["calibration", "test"]:
        root = args.cache_dir / split
        n = len(np.load(root / "images.npy", mmap_mode="r"))
        if not n:
            raise ValueError("Empty split")
        cfg[split + "_size"] = n
        for stem in ("images", "predictions", "segmentations_normalized"):
            file = root / (stem + ".npy")
            if len(np.load(file, mmap_mode="r")) != n:
                raise ValueError(f"Inconsistent cache length for {file}")
            log = root / ("progress.json" if stem == "images" else stem + "_progress.json")
            if log.exists() and json.loads(log.read_text())["completed"] != n:
                raise ValueError(f"Incomplete cache at {log}")
            cfg["cache_sha256"][split + "/" + file.name] = digest(file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("Inputs or settings changed. Select a new output directory.")
    elif any(args.output_dir.iterdir()):
        raise ValueError("Select an empty output directory.")
    else:
        path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    return cfg


def check_attributions(args, cfg, stem):
    """Validate and fingerprint each explainer before reusing any of its score chunks."""
    signature = {}
    for split in ("calibration", "test"):
        root = args.cache_dir / split
        file = root / (stem + ".npy")
        n = cfg[split + "_size"]
        if len(np.load(file, mmap_mode="r")) != n:
            raise ValueError(f"Inconsistent attribution length for {file}")
        log = root / (stem + "_progress.json")
        if log.exists() and json.loads(log.read_text())["completed"] != n:
            raise ValueError(f"Incomplete attribution cache at {log}")
        signature[split] = digest(file)
    directory = args.output_dir / "scores"
    directory.mkdir(exist_ok=True)
    path = directory / (stem + ".json")
    if path.exists() and json.loads(path.read_text()) != signature:
        raise ValueError(f"{stem} maps changed. Select a new output directory.")
    path.write_text(json.dumps(signature, indent=2) + "\n")


def score_chunks(model, data, predictor, directory, chunk_size):
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for start in range(0, len(data["images"]), chunk_size):
        stop = min(start + chunk_size, len(data["images"]))
        path = directory / f"{start}_{stop}.npy"
        if path.exists():
            scores = np.load(path)
            if scores.shape != (stop - start,) or np.isnan(scores).any():
                raise ValueError(f"Invalid scores in {path}")
        else:
            batch = {k: v[start:stop] for k, v in data.items()}
            scores = model.fit(
                batch["images"],
                batch["attributions"],
                predictor,
                segmentations=batch["segmentations"],
                original_predictions=batch["predictions"],
            ).per_image_scores
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, scores)
            os.replace(tmp, path)
        parts.append(scores)
    return model.set_calibration_scores(np.concatenate(parts))


def measure(key, model, data, predictor, cutoff):
    # Fidelity compares the original and masked classifier predictions.
    result = model.evaluate(
        data["images"],
        data["attributions"],
        predictor,
        segmentations=data["segmentations"],
        original_predictions=data["predictions"],
    )
    masks = model.masks(data["attributions"], segmentations=data["segmentations"])
    rows = []
    for i, mask in enumerate(masks):
        areas = component_areas(mask)
        correct = int(result.original_predictions[i] == result.masked_predictions[i])
        v = mask[1:] != mask[:-1]
        h = mask[:, 1:] != mask[:, :-1]
        rows.append(
            dict(
                **key,
                test_index=i,
                original=int(result.original_predictions[i]),
                masked=int(result.masked_predictions[i]),
                fidelity=correct,
                area=mask.mean(),
                components=len(areas),
                small_components=(areas < cutoff).sum(),
                edge_change=(v.sum() + h.sum()) / max(v.size + h.size, 1),
                empty=int(not mask.any()),
                nonempty_match=int(mask.any() and correct),
            )
        )
    fit = model.calibration_
    summary = dict(
        **key,
        n_calibration=fit.calibration_size,
        n_test=len(masks),
        threshold=fit.threshold,
        failed_search=int((~np.isfinite(fit.per_image_scores)).sum()),
        successes=sum(r["fidelity"] for r in rows),
        median_components=np.median([r["components"] for r in rows]),
    )
    for field in (
        "fidelity",
        "area",
        "components",
        "small_components",
        "edge_change",
        "empty",
        "nonempty_match",
    ):
        summary[field] = np.mean([r[field] for r in rows])
    return summary, rows


def main():
    args = parse_args()
    cfg = protocol(args)
    device = torch.device(args.device)
    predict = predictor_for(load_model(args.checkpoint, device), device)
    summaries, details = [], []
    for label, stem in cfg["explainers"].items():
        check_attributions(args, cfg, stem)
        cal, test = [
            load_split(args.cache_dir, s, stem, "segmentations_normalized.npy")
            for s in ("calibration", "test")
        ]
        for method in args.methods:
            for mode, size, sigma in [("raw", 0, 0.0), ("clean", args.min_size, args.smooth_sigma)]:
                model = ConformalImageExplainer(
                    method,
                    alpha=1 - args.confidence,
                    quantile_mode="paper",
                    percentiles=cfg["percentiles"],
                    min_component_size=size,
                    smooth_sigma=sigma,
                    batch_size=args.batch_size,
                )
                folder = args.output_dir / "scores" / f"{stem}_{method}_{mode}"
                score_chunks(model, cal, predict, folder, args.chunk_size)
                key = {
                    "explainer": label,
                    "method": method,
                    "mode": mode,
                    "confidence": args.confidence,
                    "min_size": size,
                    "smooth_sigma": sigma,
                }
                summary, rows = measure(key, model, test, predict, args.min_size)
                summaries.append(summary)
                details.extend(rows)
                write_csv(args.output_dir / "results.csv", summaries)
                write_csv(args.output_dir / "per_image.csv", details)
                print(
                    f"{label} {method} {mode}: {summary['successes']}/{len(rows)} "
                    f"area {summary['area']:.2%} regions {summary['components']:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
