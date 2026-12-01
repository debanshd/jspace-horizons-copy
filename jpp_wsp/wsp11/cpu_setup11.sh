#!/usr/bin/env bash
# Experiment 11 (RULE11.md), on the CPU pod, which has no volume: the harness, both checkpoints and the source lens on its own
# disk (from the public repo, checked against its pinned sha256), then the forward server in serve mode on CPU, from the GPU-recorded residuals copied
# into /workspace/wsp11. The server writes READY.
set -euo pipefail
R=/workspace/wsp11
cd "$R"
trap 'echo "FAILED at line $LINENO"; touch "$R/FAILED"' ERR
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
export HF_HOME=$R/hf UV_CACHE_DIR=$R/uvcache UV_PYTHON_INSTALL_DIR=$R/uvpython PATH="$R/bin:$PATH"
mkdir -p bin lens

stage "uv and the harness at d7efc0d"
[ -x bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$R/bin" INSTALLER_NO_MODIFY_PATH=1 sh
[ -d jpp_lens/.git ] || git clone -q https://github.com/safety-research/jpp_lens.git jpp_lens
cd jpp_lens
git checkout -q d7efc0de372e20589e899188c0cfe8434acc63ec
uv sync -q --extra cu128
cd "$R"

stage "the source lens"
curl -sSfL --retry 4 -o "lens/jl50V0_jlens_n950.pt" "https://huggingface.co/debanshd/olmo-3-7b-jpp-lenses/resolve/29c0684d59e65078d8e3e35ce7a374b149ee917e/stage1-step725000/jlens_conv950/olmo7b50pct_jlens_n950.pt"
test "$(sha256sum "lens/jl50V0_jlens_n950.pt" | cut -d' ' -f1)" = cd232f78b0c88954ac4c6b313a53002c1243e3915302b73c91a78af3efa4abf3
echo "jl50V0_jlens_n950 ok"

stage "the two checkpoints"
cd jpp_lens
uv run python - <<'PY'
import json
from huggingface_hub import snapshot_download
paths = {"lens0": "/workspace/wsp11/lens/jl50V0_jlens_n950.pt"}
for tag, rev in (("m100", "a81bae42db3975be1671e27b9c9a56da1a9f980f"), ("m50", "6bfdeb0b7d9e0cf0e076529031b7576d0dab67c3")):
    paths[tag] = snapshot_download("allenai/Olmo-3-1025-7B", revision=rev)
json.dump(paths, open("/workspace/wsp11/kernel_paths.json", "w"), indent=1)
PY

stage "the writer kernel's packages (the image's python)"
python3 -m pip install -q safetensors "transformers>=4.57,<5"

stage "the forward server on CPU (half the cores; the rest for the writer's kernel)"
nohup uv run python "$R/code/wsp11/forward_server.py" --mode serve --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/jl50V0_jlens_n950.pt" --correctness "$R/inputs/model_correctness.csv" --threads "$(( $(nproc) / 2 ))" \
  > "$R/forward_server_serve.out" 2>&1 &
stage "setup done"
touch "$R/SETUP_DONE"
