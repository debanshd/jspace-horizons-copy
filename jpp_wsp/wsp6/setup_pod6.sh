#!/usr/bin/env bash
# Experiment 6 (RULE6.md), on the pod: the harness, the two checkpoints, V0, then the forward-pass server in the background.
# Expects in /root/wsp6: code/jpp_evals (PR 18 at 3d8ccd6), code/wsp6/forward_server.py, code/frozen.json, inputs/model_correctness.csv
# (the 50% fit's grading), urls.json ({"wspV0_jpp_n64.pt": signed URL}). Writes SETUP_DONE or FAILED; the server writes READY.
set -euo pipefail
R=/root/wsp6
cd "$R"
trap 'echo "FAILED at line $LINENO"; touch "$R/FAILED"' ERR
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
export HF_HOME=$R/hf

stage "V0"
mkdir -p lens
python3 - <<'PY'
import hashlib, json, subprocess
want = json.load(open("code/frozen.json"))["sha256"]
for name, url in json.load(open("urls.json")).items():
    subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", f"lens/{name}", url], check=True)
    h = hashlib.sha256(open(f"lens/{name}", "rb").read()).hexdigest()
    if h != want[name]:
        raise SystemExit(f"{name}: sha256 {h}, frozen.json has {want[name]}")
    print(name, "ok", flush=True)
PY

stage "the writer kernel's packages (the image's python)"
python3 -m pip install -q safetensors "transformers>=4.57,<5"

stage "the harness at d7efc0d"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d jpp_lens/.git ] || git clone -q https://github.com/safety-research/jpp_lens.git jpp_lens
cd jpp_lens
git checkout -q d7efc0de372e20589e899188c0cfe8434acc63ec
uv sync -q --extra cu128

stage "the two checkpoints"
uv run python - <<'PY'
import json
from huggingface_hub import snapshot_download
paths = {"lens0": "/root/wsp6/lens/wspV0_jpp_n64.pt"}
for tag, rev in (("m100", "a81bae42db3975be1671e27b9c9a56da1a9f980f"), ("m50", "6bfdeb0b7d9e0cf0e076529031b7576d0dab67c3")):
    paths[tag] = snapshot_download("allenai/Olmo-3-1025-7B", revision=rev)
    print(tag, paths[tag], flush=True)
json.dump(paths, open("/root/wsp6/kernel_paths.json", "w"), indent=1)
PY

stage "the forward-pass server"
nohup uv run python "$R/code/wsp6/forward_server.py" --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/wspV0_jpp_n64.pt" --correctness "$R/inputs/model_correctness.csv" > "$R/forward_server.out" 2>&1 &
stage "setup done"
touch "$R/SETUP_DONE"
