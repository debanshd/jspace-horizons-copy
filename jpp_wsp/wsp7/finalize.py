"""Experiment 7 (RULE7.md), a copy of wsp6/finalize.py: the patch, npV0 with the writer's edits in /workspace/wsp7/work/edited, as a harness lens file npW_jlens.pt.

Run on the pod in the harness's environment: uv run python finalize.py /workspace/wsp7
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1])
src = torch.load(root / "lens" / "npV0_jlens.pt", map_location="cpu", weights_only=True)
J = dict(src["parameters"]["jacobians"])
edits = sorted((root / "work" / "edited").glob("lens.J.*.pt"))
for p in edits:
    L = int(p.stem.split(".")[-1])
    J[L] = torch.load(p, map_location="cpu", weights_only=True).float().contiguous()
out = root / "lens" / "npW_jlens.pt"
torch.save({"parameters": {"jacobians": J}, "source_layers": src["source_layers"],
            "config": dict(src["config"], checkpoint_name="npW_jlens")}, out)  # fmt: skip
h = hashlib.sha256(out.read_bytes()).hexdigest()
(root / "patch.json").write_text(json.dumps({"edited_layers": [int(p.stem.split(".")[-1]) for p in edits], "sha256": h}, indent=1))
print(json.dumps({"edited_layers": [int(p.stem.split(".")[-1]) for p in edits], "sha256": h}))
