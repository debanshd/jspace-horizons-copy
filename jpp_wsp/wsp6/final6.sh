#!/usr/bin/env bash
# Experiment 6's final scoring (RULE6.md), on the pod after the freeze: the patch, V0 and the logit lens on the 50% model's held-out
# split (readout filtered and full, and probe-swap), with the harness's run_cli.py. Writes /root/wsp6/final/ and FINAL_DONE.
set -euo pipefail
R=/root/wsp6
trap 'echo "FAILED at line $LINENO"; touch "$R/FINAL_FAILED"' ERR
export HF_HOME=$R/hf PATH="$HOME/.local/bin:$PATH"
cd "$R/jpp_lens"
test "$(sha256sum "$R/lens/wspW_jpp_n64.pt" | cut -d' ' -f1)" = df0d15f83ab5bd934fc342996ed310d1737a3057f65620c4603c5bf0f8eb570d
OUT=$R/final/olmo-3-7b-50pct
mkdir -p "$OUT"
CLI=("$R/code/jpp_evals/run_cli.py")
COMMON=(--model-key olmo-3-7b-50pct --hf-model-name allenai/Olmo-3-1025-7B --layers 4,8,12,16,20,24,28)
LENSES=(--lens "$R/lens/wspW_jpp_n64.pt" "$R/lens/wspV0_jpp_n64.pt" logit)
ITEMS=(--items held-out:0 --correctness-csv "$R/inputs/model_correctness.csv")
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --out "$OUT/readout_filtered.csv"
echo "=== readout_filtered done"
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --no-readout-filter --out "$OUT/readout_full.csv"
echo "=== readout_full done"
uv run python "${CLI[@]}" probe-swap "${COMMON[@]}" "${LENSES[@]}" --out "$OUT/probe_swap.parquet"
echo "=== probe_swap done"
touch "$R/FINAL_DONE"
