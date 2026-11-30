#!/usr/bin/env bash
# Experiment 7's final scoring (RULE7.md), on a GPU pod with the volume, after the freeze: the patch, npV0 and the logit lens on the
# 50% model's held-out split (readout filtered and full, probe-swap), with run_cli.py. Writes final/ and FINAL_DONE.
set -euo pipefail
R=/workspace/wsp7
trap 'echo "FAILED at line $LINENO"; touch "$R/FINAL_FAILED"' ERR
export HF_HOME=$R/hf UV_CACHE_DIR=$R/uvcache UV_PYTHON_INSTALL_DIR=$R/uvpython PATH="$R/bin:$PATH"
cd "$R/jpp_lens"
test "$(sha256sum "$R/lens/npW_jlens.pt" | cut -d' ' -f1)" = "$(cat "$R/patch_sha256.txt")"
OUT=$R/final/olmo-3-7b-50pct
mkdir -p "$OUT"
CLI=("$R/code/jpp_evals/run_cli.py")
COMMON=(--model-key olmo-3-7b-50pct --hf-model-name allenai/Olmo-3-1025-7B --layers 4,8,12,16,20,24,28)
LENSES=(--lens "$R/lens/npW_jlens.pt" "$R/lens/npV0_jlens.pt" logit)
ITEMS=(--items held-out:0 --correctness-csv "$R/inputs/model_correctness.csv")
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --out "$OUT/readout_filtered.csv"
echo "=== readout_filtered done"
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --no-readout-filter --out "$OUT/readout_full.csv"
echo "=== readout_full done"
uv run python "${CLI[@]}" probe-swap "${COMMON[@]}" "${LENSES[@]}" --out "$OUT/probe_swap.parquet"
echo "=== probe_swap done"
touch "$R/FINAL_DONE"
