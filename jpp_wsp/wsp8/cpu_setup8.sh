#!/usr/bin/env bash
# Experiment 8 (RULE8.md), on the CPU pod, which has no volume: the harness, both checkpoints and j50V0 on its own disk (j50V0 by a
# signed link, checked against frozen.json), then the forward server in serve mode on CPU, from the GPU-recorded residuals copied
# into /workspace/wsp8. The server writes READY.
set -euo pipefail
R=/workspace/wsp8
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

stage "the 50% J++ lens"
python3 - <<'PY'
import hashlib, json, subprocess
want = json.load(open("code/frozen.json"))["sha256"]["olmo7b50pct_jpp_n64.pt"]
url = json.load(open("urls.json"))["olmo7b50pct_jpp_n64.pt"]
subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", "lens/j50V0_jpp_n64.pt", url], check=True)
h = hashlib.sha256(open("lens/j50V0_jpp_n64.pt", "rb").read()).hexdigest()
assert h == want, (h, want)
print("j50V0 ok", flush=True)
PY

stage "the two checkpoints"
cd jpp_lens
uv run python - <<'PY'
import json
from huggingface_hub import snapshot_download
paths = {"lens0": "/workspace/wsp8/lens/j50V0_jpp_n64.pt"}
for tag, rev in (("m100", "a81bae42db3975be1671e27b9c9a56da1a9f980f"), ("m50", "6bfdeb0b7d9e0cf0e076529031b7576d0dab67c3")):
    paths[tag] = snapshot_download("allenai/Olmo-3-1025-7B", revision=rev)
json.dump(paths, open("/workspace/wsp8/kernel_paths.json", "w"), indent=1)
PY

stage "the writer kernel's packages (the image's python)"
python3 -m pip install -q safetensors "transformers>=4.57,<5"

stage "the forward server on CPU (half the cores; the rest for the writer's kernel)"
nohup uv run python "$R/code/wsp8/forward_server.py" --mode serve --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/j50V0_jpp_n64.pt" --correctness "$R/inputs/model_correctness.csv" --threads "$(( $(nproc) / 2 ))" \
  > "$R/forward_server_serve.out" 2>&1 &
stage "setup done"
touch "$R/SETUP_DONE"
