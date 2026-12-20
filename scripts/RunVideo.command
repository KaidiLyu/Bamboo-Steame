#!/bin/bash
# Run on the project Mac with a chosen file or POSIX path.
set -eu
start="$PWD"
cd "$(dirname "$0")/.."
base="$HOME/Documents/Codex/2026-12-19/new-chat/conformal-image-explainers"
modeldir="${VIDEO_PROJECT:-$base}"
if [[ -f outputs/imagenette_resnet50_stretch/best.pt && -f outputs/cleanup_explainer_retrained/best.pt ]]; then modeldir="$PWD"; fi
py="${VIDEO_PYTHON:-$HOME/Documents/Codex/2026-11-13/new-chat-3/.venv/bin/python}"
if [[ ! -x "$py" ]]; then py=python3; fi
ff="$HOME/Documents/Codex/2026-09-15/ni-h/work/audio-check/venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"
if [[ -z "${FFMPEG:-}" && -x "$ff" ]]; then export FFMPEG="$ff"; fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin:$PATH"
export NODE_PATH="${NODE_PATH:-$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules}"
if [[ $# -eq 0 ]]; then
  video="$(osascript -e 'POSIX path of (choose file with prompt "选择要解释的短视频")')"
else
  video="$1"
  if [[ "$video" != /* ]]; then video="$start/$video"; fi
fi
mkdir -p outputs
out="$(mktemp -d "$PWD/outputs/video_run_XXXXXX")"
echo "结果目录 $out"
"$py" -u scripts/run_video_experiment.py "$video" --output "$out" --fps 10 \
 --checkpoint "$modeldir/outputs/imagenette_resnet50_stretch/best.pt" \
 --fastshap "$modeldir/outputs/cleanup_explainer_retrained/best.pt"
if command -v node >/dev/null && node -e "require('@napi-rs/canvas')" 2>/dev/null && [[ "$("$py" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['frames']))" "$out/run.json")" -le 1200 ]]; then
  node scripts/render_video_demo.cjs "$video" "$out" "$out"
fi
echo "已生成到 $out"
