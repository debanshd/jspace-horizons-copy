#!/usr/bin/env bash
# On a GPU pod, driven through Jupyter by jpp_wsp/pod.py: experiment 5 (RULE5.md), the nine jeeva-derived lenses and the logit lens
# on the 50% model's held-out split, readout and probe-swap. Expects in $WORK: code/jpp_evals, code/frozen5.json,
# inputs/model_correctness.csv (the 50% fit's grading), urls.json. Writes out/olmo-3-7b-50pct/ and DONE or FAILED.
set -euo pipefail
WORK=/workspace/wsp
cd "$WORK"
trap 'echo "FAILED at line $LINENO"; touch "$WORK/FAILED"' ERR
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
export HF_HOME=$WORK/hf

stage "download and check the lenses"
LENSDIR=$WORK/lenses
mkdir -p "$LENSDIR"
python3 - <<'EOF'
import hashlib, json, subprocess
want = {}
for f in ("code/frozen5.json",):
    want |= json.load(open(f))["sha256"]
for name, url in json.load(open("urls.json")).items():
    out = f"lenses/{name}"
    subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", out, url], check=True)
    h = hashlib.sha256()
    with open(out, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != want.get(name):
        raise SystemExit(f"{name}: sha256 {h.hexdigest()}, frozen5.json has {want.get(name)}")
    print(name, "ok", flush=True)
EOF

stage "the harness at d7efc0d"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d jpp_lens/.git ] || git clone -q https://github.com/safety-research/jpp_lens.git jpp_lens
cd jpp_lens
git checkout -q d7efc0de372e20589e899188c0cfe8434acc63ec
uv sync -q --extra cu128

stage "the evals"
OUT=$WORK/out/olmo-3-7b-50pct
mkdir -p "$OUT"
CLI=("$WORK/code/jpp_evals/run_cli.py")
COMMON=(--model-key olmo-3-7b-50pct --hf-model-name allenai/Olmo-3-1025-7B --layers 4,8,12,16,20,24,28)
LENSES=(--lens "$LENSDIR"/jv*.pt logit)
# the split experiments 1 and 2 were scored on
ITEMS=(--items held-out:0 --correctness-csv "$WORK/inputs/model_correctness.csv")
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --out "$OUT/readout_filtered.csv"
stage "readout_filtered done"
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --no-readout-filter --out "$OUT/readout_full.csv"
stage "readout_full done"
uv run python "${CLI[@]}" probe-swap "${COMMON[@]}" "${LENSES[@]}" --out "$OUT/probe_swap.parquet"
stage "probe_swap done"
stage "done"
touch "$WORK/DONE"
