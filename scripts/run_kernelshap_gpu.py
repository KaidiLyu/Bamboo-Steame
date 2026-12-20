"""Run the team's Imagenette KernelSHAP workflow on an NVIDIA GPU.

Smoke results exercise the pipeline only and are not benchmark results.
Run from the repository root using the same environment for all stages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import captum
import numpy as np
import sklearn
import skimage
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_SHA256 = "6aedf4a803d791f814f515bf52ce63c02ad159f2251f2be5ebbb3e6f533343df"


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="CPU is available only for local smoke testing")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--perturbations-per-eval", type=int, default=4)
    parser.add_argument("--preflight-only", action="store_true", help="Check GPU, model, data and space without running the experiment")
    args = parser.parse_args()
    # Child scripts run from ROOT, which may differ from the caller's cwd.
    args.data_root = args.data_root.resolve()
    if args.batch_size < 1 or args.perturbations_per_eval < 1:
        parser.error("batch sizes must be positive")
    if args.device == "cpu" and args.mode != "smoke":
        raise SystemExit("CPU mode is for local smoke tests only; use CUDA for the full job.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. Use a GPU compute node with CUDA-enabled PyTorch.")
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise SystemExit("This workflow uses CUDA bfloat16, but this GPU does not support it. Do not start the experiment; select a compatible GPU or separately validate a precision change.")
    checkpoint = ROOT / "outputs/imagenette_resnet50_stretch/best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Missing model checkpoint: {checkpoint}")
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != EXPECTED_MODEL_SHA256:
        raise SystemExit("Model checkpoint checksum does not match the team's released model.")
    try:
        dataset = torchvision.datasets.Imagenette(args.data_root, split="val", size="320px", download=False)
    except (RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f"Imagenette 320px is missing from {args.data_root}: {exc}") from exc
    if len(dataset) != 3925:
        raise SystemExit(f"Expected 3925 official validation images, got {len(dataset)}")
    split = json.loads((ROOT / "outputs/imagenette_split.json").read_text())
    calibration_indices = split["calibration_indices"]
    test_indices = split["test_indices"]
    if (len(calibration_indices) != 2924 or len(test_indices) != 1001
        or set(calibration_indices) & set(test_indices)
        or set(calibration_indices) | set(test_indices) != set(range(len(dataset)))
        or dataset.class_to_idx != split["class_to_idx"]):
        raise SystemExit("Dataset classes or calibration/test split do not match the project protocol.")
    disk_free = shutil.disk_usage(ROOT).free
    if args.device == "cuda":
        gpu_free, gpu_total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name(0)}; free/total VRAM: {gpu_free / 2**30:.1f}/{gpu_total / 2**30:.1f} GiB; free disk: {disk_free / 2**30:.1f} GiB", flush=True)
    else:
        print(f"CPU smoke test; free disk: {disk_free / 2**30:.1f} GiB", flush=True)
    print("Data: 2,924 calibration / 1,001 test images; class map and split match.", flush=True)
    if args.preflight_only:
        if args.device == "cuda":
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model = torchvision.models.resnet50(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, len(state["class_names"]))
            model.load_state_dict(state["model"])
            model = model.to("cuda").eval()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(torch.zeros((1, 3, 224, 224), device="cuda"))
            if logits.shape != (1, 10) or not torch.isfinite(logits).all():
                raise SystemExit("GPU model preflight produced invalid output.")
            print("GPU model forward pass completed.", flush=True)
        print("Basic preflight passed. Run the smoke test on this GPU before a full job.", flush=True)
        return

    cache = ROOT / f"outputs/kernelshap_{args.mode}_cache_recomputed"
    results = ROOT / f"outputs/kernelshap_{args.mode}_results_recomputed"
    results.mkdir(parents=True, exist_ok=True)
    versions = {
        "mode": args.mode,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "captum": captum.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "scikit_image": skimage.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "checkpoint_sha256": checkpoint_hash,
        "split_sha256": sha256(ROOT / "outputs/imagenette_split.json"),
        "code_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted((ROOT / "scripts").glob("*.py"))
        } | {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted((ROOT / "src/conformal_explainer").rglob("*.py"))
        },
        "dataset_root": str(args.data_root.resolve()),
        "feature_mode": "elements",
        "kernelshap_samples": 25,
        "perturbations_per_eval": args.perturbations_per_eval,
        "calibration_chunk_size": 16,
        "seed": 2025,
    }
    metadata = results / "run_environment.json"
    if metadata.exists() and json.loads(metadata.read_text()) != versions:
        raise SystemExit(f"Existing run metadata differs: {metadata}. Preserve or rename old outputs before rerunning.")
    metadata.write_text(json.dumps(versions, indent=2) + "\n")
    common = [sys.executable]
    jobs = [
        common + ["scripts/cache_imagenette_attributions.py", "--data-root", str(args.data_root),
                  "--checkpoint", str(checkpoint), "--output-dir", str(cache), "--methods", "saliency",
                  "--device", args.device, "--batch-size", str(args.batch_size)],
        common + ["scripts/cache_normalized_segmentations.py", "--cache-dir", str(cache)],
        common + ["scripts/cache_kernel_shap.py", "--cache-dir", str(cache), "--checkpoint", str(checkpoint),
                  "--device", args.device, "--feature-mode", "elements", "--n-samples", "25",
                  "--perturbations-per-eval", str(args.perturbations_per_eval)],
        common + ["scripts/run_cached_conformal_experiments.py", "--cache-dir", str(cache),
                  "--checkpoint", str(checkpoint), "--output-dir", str(results),
                  "--explainers", "kernel_shap_elements_n25_stretch", "--segmentation-name",
                  "segmentations_normalized.npy", "--quantile-mode", "paper", "--device", args.device, "--batch-size", str(args.batch_size), "--calibration-chunk-size", "16"],
    ]
    if args.mode == "smoke":
        jobs[0] += ["--limit", "8"]
        jobs[3] += ["--confidences", "0.95"]
        print("SMOKE TEST ONLY: 8 calibration and 8 test images; metrics are not benchmark results.", flush=True)
    for index, job in enumerate(jobs, start=1):
        print(f"\nStage {index}/{len(jobs)}: {subprocess.list2cmdline(job)}", flush=True)
        subprocess.run(job, cwd=ROOT, check=True)
    print(f"Results: {results}", flush=True)


if __name__ == "__main__":
    main()
