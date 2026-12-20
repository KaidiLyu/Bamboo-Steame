#!/usr/bin/env bash
# Build an independent 48 + 48 Imagenette pilot using the local model bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
data_root=${1:-data}
python_bin=${PYTHON:-python3}
cache=outputs/cleanup_cache_recomputed
surrogate=outputs/cleanup_surrogate_retrained
explainer=outputs/cleanup_explainer_retrained
for folder in "$cache" "$surrogate" "$explainer"; do
    if [[ -e "$folder" ]]; then
        echo "Pilot inputs already exist at $folder. Keep them for evaluation or use a fresh project copy." >&2
        exit 1
    fi
done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
"$python_bin" scripts/cache_imagenette_attributions.py --data-root "$data_root" --device cpu \
    --methods saliency input_x_gradient --output-dir "$cache" --limit 48 --batch-size 4
"$python_bin" scripts/cache_normalized_segmentations.py --cache-dir "$cache"
"$python_bin" scripts/cache_gradient_shap.py --cache-dir "$cache" --device cpu --batch-size 4
"$python_bin" scripts/cache_kernel_shap.py --cache-dir "$cache" --device cpu --feature-mode elements \
    --n-samples 25 --perturbations-per-eval 4
common=(--data-root "$data_root" --device cpu --limit-train 256 --limit-val 48 --batch-size 8 --init-from-classifier)
"$python_bin" scripts/train_fastshap_surrogate_imagenette.py "${common[@]}" \
    --surrogate-style original --epochs 3 --lr 0.00005 --output-dir "$surrogate"
"$python_bin" scripts/train_fastshap_original_imagenette.py "${common[@]}" \
    --surrogate-checkpoint "$surrogate/best.pt" --epochs 4 --output-dir "$explainer"
"$python_bin" scripts/cache_fastshap_original.py --device cpu --batch-size 8 \
    --cache-dir "$cache" --checkpoint "$explainer/best.pt" --output-name fastshap_pilot
