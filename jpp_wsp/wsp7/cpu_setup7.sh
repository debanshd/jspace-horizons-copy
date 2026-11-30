#!/usr/bin/env bash
# Experiment 7 (RULE7.md, amendment 2), on the CPU pod, which has no volume: the harness, the checkpoints and npV0 on its own disk,
# then the forward server in serve mode on CPU, from the GPU-recorded residuals copied into /workspace/wsp7. The server writes READY.
set -euo pipefail
R=/workspace/wsp7
cd "$R"
trap 'echo "FAILED at line $LINENO"; touch "$R/FAILED"' ERR
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
export HF_HOME=$R/hf UV_CACHE_DIR=$R/uvcache UV_PYTHON_INSTALL_DIR=$R/uvpython PATH="$R/bin:$PATH"

stage "uv and the harness at d7efc0d"
mkdir -p bin lens
[ -x bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$R/bin" INSTALLER_NO_MODIFY_PATH=1 sh
[ -d jpp_lens/.git ] || git clone -q https://github.com/safety-research/jpp_lens.git jpp_lens
cd jpp_lens
git checkout -q d7efc0de372e20589e899188c0cfe8434acc63ec
uv sync -q --extra cu128

stage "Neuronpedia's J-lens, converted"
curl -sSfL --retry 4 -o "$R/lens/np_source.pt" "https://huggingface.co/neuronpedia/jacobian-lens/resolve/e166deb5ad540932100ef803c8c9bcc2a5453694/olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
uv run python "$R/code/wsp7/convert_np.py" "$R/lens/np_source.pt" "$R/lens"

stage "the two checkpoints"
uv run python - <<'PY'
import json
from huggingface_hub import snapshot_download
paths = {"lens0": "/workspace/wsp7/lens/npV0_jlens.pt"}
for tag, rev in (("m100", "a81bae42db3975be1671e27b9c9a56da1a9f980f"), ("m50", "6bfdeb0b7d9e0cf0e076529031b7576d0dab67c3")):
    paths[tag] = snapshot_download("allenai/Olmo-3-1025-7B", revision=rev)
    print(tag, paths[tag], flush=True)
json.dump(paths, open("/workspace/wsp7/kernel_paths.json", "w"), indent=1)
PY

stage "the writer kernel's packages (the image's python)"
python3 -m pip install -q safetensors "transformers>=4.57,<5"

stage "the forward server on CPU (half the cores; the rest for the writer's kernel)"
nohup uv run python "$R/code/wsp7/forward_server.py" --mode serve --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/npV0_jlens.pt" --correctness "$R/inputs/model_correctness.csv" --threads "$(( $(nproc) / 2 ))" \
  > "$R/forward_server_serve.out" 2>&1 &
stage "setup done"
touch "$R/SETUP_DONE"
