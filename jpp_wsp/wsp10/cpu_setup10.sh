#!/usr/bin/env bash
# Experiment 10 (RULE9.md), on the CPU pod, which has no volume: the harness, both checkpoints and the source lens on its own
# disk (from the public repo, checked against its pinned sha256), then the forward server in serve mode on CPU, from the GPU-recorded residuals copied
# into /workspace/wsp10. The server writes READY.
set -euo pipefail
R=/workspace/wsp10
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
curl -sSfL --retry 4 -o "lens/c50V0_jpp_n625.pt" "https://huggingface.co/debanshd/olmo-3-7b-jpp-lenses/resolve/29c0684d59e65078d8e3e35ce7a374b149ee917e/stage1-step725000/jpp_conv625/olmo7b50pct_jpp_n625.pt"
test "$(sha256sum "lens/c50V0_jpp_n625.pt" | cut -d' ' -f1)" = af4e8b55c2b06913b0999389b1b7a49f319853f67f92db2c3fee392f294d12fa
echo "c50V0_jpp_n625 ok"

stage "the two checkpoints"
cd jpp_lens
uv run python - <<'PY'
import json
from huggingface_hub import snapshot_download
paths = {"lens0": "/workspace/wsp10/lens/c50V0_jpp_n625.pt"}
for tag, rev in (("m100", "a81bae42db3975be1671e27b9c9a56da1a9f980f"), ("m50", "6bfdeb0b7d9e0cf0e076529031b7576d0dab67c3")):
    paths[tag] = snapshot_download("allenai/Olmo-3-1025-7B", revision=rev)
json.dump(paths, open("/workspace/wsp10/kernel_paths.json", "w"), indent=1)
PY

stage "the writer kernel's packages (the image's python)"
python3 -m pip install -q safetensors "transformers>=4.57,<5"

stage "the forward server on CPU (half the cores; the rest for the writer's kernel)"
nohup uv run python "$R/code/wsp10/forward_server.py" --mode serve --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/c50V0_jpp_n625.pt" --correctness "$R/inputs/model_correctness.csv" --threads "$(( $(nproc) / 2 ))" \
  > "$R/forward_server_serve.out" 2>&1 &
stage "setup done"
touch "$R/SETUP_DONE"
