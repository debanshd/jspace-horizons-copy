#!/usr/bin/env bash
# Experiment 11's final scoring (RULE11.md), on a GPU pod with the EU-NL-1 volume, after the freeze: the frozen edits (signed links in
# edit_urls.json, checked against frozen11.json) and the source jl50V0 (public, pinned sha256) rebuild the patch, checked against its
# frozen sha256; then the patch, jl50V0, Neuronpedia's J-lens (experiment 7's npV0, on the volume) and the logit lens on the released
# model's held-out split (readout filtered and full, probe-swap). Reuses experiment 7's harness, Python and checkpoints on the volume.
set -euo pipefail
R=/workspace/wsp11
I=/workspace/wsp7
cd "$R"
trap 'echo "FAILED at line $LINENO"; touch "$R/FINAL_FAILED"' ERR
export HF_HOME=$I/hf UV_CACHE_DIR=$I/uvcache UV_PYTHON_INSTALL_DIR=$I/uvpython PATH="$I/bin:$PATH"
mkdir -p lens work/edited
curl -sSfL --retry 4 -o lens/jl50V0_jlens_n950.pt "https://huggingface.co/debanshd/olmo-3-7b-jpp-lenses/resolve/29c0684d59e65078d8e3e35ce7a374b149ee917e/stage1-step725000/jlens_conv950/olmo7b50pct_jlens_n950.pt"
test "$(sha256sum lens/jl50V0_jlens_n950.pt | cut -d' ' -f1)" = cd232f78b0c88954ac4c6b313a53002c1243e3915302b73c91a78af3efa4abf3
cp "$I/lens/npV0_jlens.pt" lens/npV0_jlens.pt
python3 - <<'PY'
import hashlib, json, subprocess
urls = json.load(open("edit_urls.json")); want = json.load(open("code/frozen11.json"))
for n, u in urls.items():
    subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", f"work/edited/{n}", u], check=True)
    assert hashlib.sha256(open(f"work/edited/{n}", "rb").read()).hexdigest() == want["edits_sha256"][n], n
print("edits ok", flush=True)
PY
cd "$I/jpp_lens"
uv run python "$R/code/wsp11/finalize.py" "$R"
test "$(sha256sum "$R/lens/jl50W_jlens_n950.pt" | cut -d' ' -f1)" = "$(python3 -c "import json; print(json.load(open('$R/code/frozen11.json'))['sha256']['jl50W_jlens_n950.pt'])")"
echo "patch matches its frozen sha256"
OUT=$R/final/olmo-3-7b
mkdir -p "$OUT"
CLI=("$R/code/jpp_evals/run_cli.py")
COMMON=(--model-key olmo-3-7b --hf-model-name allenai/Olmo-3-1025-7B --layers 4,8,12,16,20,24,28)
LENSES=(--lens "$R/lens/jl50W_jlens_n950.pt" "$R/lens/jl50V0_jlens_n950.pt" "$R/lens/npV0_jlens.pt" logit)
ITEMS=(--items held-out:0 --correctness-csv "$R/inputs/model_correctness.csv")
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --out "$OUT/readout_filtered.csv"
echo "=== readout_filtered done"
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --no-readout-filter --out "$OUT/readout_full.csv"
echo "=== readout_full done"
uv run python "${CLI[@]}" probe-swap "${COMMON[@]}" "${LENSES[@]}" --out "$OUT/probe_swap.parquet"
echo "=== probe_swap done"
touch "$R/FINAL_DONE"
