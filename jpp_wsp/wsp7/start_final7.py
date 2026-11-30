"""Experiment 7's final scoring (RULE7.md), started from this session once a GPU pod is up on the volume: the frozen edits are
fetched with signed links and checked against frozen7.json, the patch is rebuilt on the volume (finalize.py) and checked against
its frozen sha256 by final7.sh, which then scores it.

    python jpp_wsp/wsp7/start_final7.py --state <GPU pod state json>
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

EDITS_REVISION = "745bc9eeedff8a0fef401c675d4b4b021f7d7ffc"  # wsp/np_writer_edits on debanshd/jspace-omni-jpp-runs
R = "workspace/wsp7"
RUN = r"""set -e
cd /workspace/wsp7
rm -rf work/edited && mkdir -p work/edited
python3 - <<'PY'
import hashlib, json, subprocess
urls = json.load(open("edit_urls.json")); want = json.load(open("code/frozen7.json"))
for n, u in urls.items():
    subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", f"work/edited/{n}", u], check=True)
    h = hashlib.sha256(open(f"work/edited/{n}", "rb").read()).hexdigest()
    assert h == want["edits_sha256"][n], (n, h)
print("edits ok", flush=True)
open("patch_sha256.txt", "w").write(want["sha256"]["npW_jlens.pt"])
PY
export PATH=/workspace/wsp7/bin:$PATH UV_CACHE_DIR=/workspace/wsp7/uvcache UV_PYTHON_INSTALL_DIR=/workspace/wsp7/uvpython HF_HOME=/workspace/wsp7/hf
cd jpp_lens && uv run python /workspace/wsp7/code/wsp7/finalize.py /workspace/wsp7
cd /workspace/wsp7 && bash code/wsp7/final7.sh
"""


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
    frozen = json.loads((HERE.parent / "frozen7.json").read_text())
    urls = {n: signed(f"wsp/np_writer_edits/{n}", EDITS_REVISION) for n in frozen["edits_sha256"]}
    files = {f"{R}/edit_urls.json": json.dumps(urls).encode(), f"{R}/code/frozen7.json": (HERE.parent / "frozen7.json").read_bytes(),
             f"{R}/code/wsp7/finalize.py": (HERE / "finalize.py").read_bytes(), f"{R}/code/wsp7/final7.sh": (HERE / "final7.sh").read_bytes(),
             f"{R}/code/wsp7/final_run7.sh": RUN.encode()}  # fmt: skip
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
    jp.run(f"cd /{R} && nohup bash code/wsp7/final_run7.sh > final.log 2>&1 &")
    print("final started")


if __name__ == "__main__":
    main()
