"""Experiment 11's final scoring (RULE11.md), started from this session once a GPU pod is up on the EU-NL-1 volume: uploads the code,
inputs and signed links to the frozen edits, then runs final11.sh.

    python jpp_wsp/wsp11/start_final11.py --state <GPU pod state json>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pod import Jupyter, signed  # noqa: E402

EDITS_REVISION = "2486c1553c5f65095d53c47cb73e3d8ed2c8afab"  # wsp/jl50_writer_edits on debanshd/jspace-omni-jpp-runs
R = "workspace/wsp11"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", type=Path, required=True)
    args = ap.parse_args()
    jp = Jupyter(json.loads(args.state.read_text()))
    for _ in range(60):
        try:
            if jp.get("/api/status").status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    else:
        raise SystemExit("Jupyter did not answer in 10 minutes")
    frozen = json.loads((HERE.parent / "frozen11.json").read_text())
    files = {f"{R}/edit_urls.json": json.dumps({n: signed(f"wsp/jl50_writer_edits/{n}", EDITS_REVISION) for n in frozen["edits_sha256"]}).encode(),
             f"{R}/code/frozen11.json": (HERE.parent / "frozen11.json").read_bytes(),
             f"{R}/inputs/model_correctness.csv": (HERE.parent / "inputs100" / "model_correctness.csv").read_bytes()}  # fmt: skip
    for f in ("finalize.py", "final11.sh"):
        files[f"{R}/code/wsp11/{f}"] = (HERE / f).read_bytes()
    for f in sorted(Path("/home/user/pr18/jpp_evals").glob("*.py")):
        files[f"{R}/code/jpp_evals/{f.name}"] = f.read_bytes()
    for remote, data in files.items():
        for _attempt in range(5):
            try:
                jp.put_file(remote, data)
                break
            except requests.RequestException as e:
                print("retry", remote, e)
                time.sleep(10)
        else:
            raise SystemExit(f"could not upload {remote}")
    jp.run(f"cd /{R} && nohup bash code/wsp11/final11.sh > final.log 2>&1 &")
    print("final started")


if __name__ == "__main__":
    main()
