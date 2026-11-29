#!/usr/bin/env bash
# On a GPU pod, driven through Jupyter by jpp_wsp/pod.py: experiment 4 (RULE4.md), the readouts of the native 50% J++ lens, the
# transported lenses and the logit lens on the 50% model's recorded failures. Expects in $WORK: code/jpp_evals, code/frozen.json,
# code/frozen2.json, inputs/model_correctness.csv (the 50% grading with its column flipped), urls.json. Writes out/olmo-3-7b-50pct/
# and DONE or FAILED.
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
for f in ("code/frozen.json", "code/frozen2.json"):
    want |= json.load(open(f))["sha256"]
for name, url in json.load(open("urls.json")).items():
    out = f"lenses/{name}"
    subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", out, url], check=True)
    h = hashlib.sha256()
    with open(out, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != want.get(name):
        raise SystemExit(f"{name}: sha256 {h.hexdigest()}, frozen.json and frozen2.json have {want.get(name)}")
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
LENSES=(--lens "$LENSDIR"/olmo7b50pct_jpp_n64.pt "$LENSDIR"/wspV?_jpp_n64.pt "$LENSDIR"/wspP?_jpp_n64.pt logit)
# every kept item: the flipped correctness column keeps exactly the 50% model's failures
ITEMS=(--items all --correctness-csv "$WORK/inputs/model_correctness.csv")
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --out "$OUT/readout_filtered.csv"
stage "readout_filtered done"
uv run python "${CLI[@]}" evaluate "${COMMON[@]}" "${LENSES[@]}" "${ITEMS[@]}" --no-readout-filter --out "$OUT/readout_full.csv"
stage "readout_full done"
stage "done"
touch "$WORK/DONE"
