#!/usr/bin/env bash
# Experiment 7 (RULE7.md), on the CPU pod with the volume: the writer kernel's packages, then the forward server's serve mode on CPU,
# from the harness, Python and residuals the GPU pod left on the volume. The server writes READY.
set -euo pipefail
R=/workspace/wsp7
cd "$R"
trap 'echo "FAILED at line $LINENO"; touch "$R/FAILED"' ERR
export HF_HOME=$R/hf UV_CACHE_DIR=$R/uvcache UV_PYTHON_INSTALL_DIR=$R/uvpython PATH="$R/bin:$PATH"
echo "=== $(date -u +%H:%M:%S) the writer kernel's packages"
python3 -m pip install -q safetensors "transformers>=4.57,<5"
echo "=== $(date -u +%H:%M:%S) the forward server on CPU"
cd jpp_lens
# half the cores for the server, the rest for the writer's kernel
nohup uv run python "$R/code/wsp7/forward_server.py" --mode serve --root "$R" --jpp-evals "$R/code/jpp_evals" \
  --lens0 "$R/lens/npV0_jlens.pt" --correctness "$R/inputs/model_correctness.csv" --threads "$(( $(nproc) / 2 ))" \
  > "$R/forward_server_serve.out" 2>&1 &
echo "=== started"
