#!/usr/bin/env bash
# Experiment 8's final scoring (RULE8.md), on a GPU pod with the volume, after the freeze: the patch, npV0 and the logit lens on the
# released model's held-out split (readout filtered and full, probe-swap), with run_cli.py. Writes final/ and FINAL_DONE.
set -euo pipefail
R=/workspace/wsp8
trap 'echo "FAILED at line $LINENO"; touch "$R/FINAL_FAILED"' ERR
I=/workspace/wsp7  # experiment 7's harness, Python and checkpoints on the volume
export HF_HOME=$I/hf UV_CACHE_DIR=$I/uvcache UV_PYTHON_INSTALL_DIR=$I/uvpython PATH="$I/bin:$PATH"
cd "$I/jpp_lens"
test "$(sha256sum "$R/lens/j50W_jpp_n64.pt" | cut -d' ' -f1)" = "$(cat "$R/patch_sha256.txt")"
OUT=$R/final/olmo-3-7b
mkdir -p "$OUT"
CLI=("$R/code/jpp_evals/run_cli.py")
COMMON=(--model-key olmo-3-7b --hf-model-name allenai/Olmo-3-1025-7B --layers 4,8,12,16,20,24,28)
LENSES=(--lens "$R/lens/j50W_jpp_n64.pt" "$R/lens/j50V0_jpp_n64.pt" logit)
ITEMS=(--items held-out:0 --correctness-csv "$R/inputs/model_correctness.csv")
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --out "$OUT/readout_filtered.csv"
echo "=== readout_filtered done"
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --no-readout-filter --out "$OUT/readout_full.csv"
echo "=== readout_full done"
uv run python "${CLI[@]}" probe-swap "${COMMON[@]}" "${LENSES[@]}" --out "$OUT/probe_swap.parquet"
echo "=== probe_swap done"
touch "$R/FINAL_DONE"
