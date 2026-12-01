#!/usr/bin/env bash
# Experiment 8 (RULE8.md), on the GPU pod with the EU-NL-1 volume at /workspace: reuses experiment 7's harness, Python and checkpoints
# there (/workspace/wsp7), fetches the 50% J++ lens (signed link in urls.json, checked against frozen.json), then the forward server's
# record mode on the released model. Experiment 8's own files are in /workspace/wsp8. Writes GPU_DONE or FAILED.
set -euo pipefail
R=/workspace/wsp8
I=/workspace/wsp7
cd "$R"
trap 'echo "FAILED at line $LINENO"; touch "$R/FAILED"' ERR
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
export HF_HOME=$I/hf UV_CACHE_DIR=$I/uvcache UV_PYTHON_INSTALL_DIR=$I/uvpython PATH="$I/bin:$PATH"
mkdir -p lens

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
cd "$I/jpp_lens"
uv run python - <<'PY'
import json
from huggingface_hub import snapshot_download
paths = {"lens0": "/workspace/wsp8/lens/j50V0_jpp_n64.pt"}
for tag, rev in (("m100", "a81bae42db3975be1671e27b9c9a56da1a9f980f"), ("m50", "6bfdeb0b7d9e0cf0e076529031b7576d0dab67c3")):
    paths[tag] = snapshot_download("allenai/Olmo-3-1025-7B", revision=rev)
json.dump(paths, open("/workspace/wsp8/kernel_paths.json", "w"), indent=1)
PY

stage "residuals and the scorer check (GPU), on the released model"
uv run python "$R/code/wsp8/forward_server.py" --mode record --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/j50V0_jpp_n64.pt" --correctness "$R/inputs/model_correctness.csv"
stage "done"
touch "$R/GPU_DONE"
