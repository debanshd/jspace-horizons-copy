"""Experiment 11 (RULE11.md), a copy of wsp6/finalize.py: the patch, j50V0 with the writer's edits in /workspace/wsp11/work/edited, as a harness lens file jl50W_jlens_n950.pt.

Run on the pod in the harness's environment: uv run python finalize.py /workspace/wsp11
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1])
src = torch.load(root / "lens" / "jl50V0_jlens_n950.pt", map_location="cpu", weights_only=True)
J = dict(src["parameters"]["jacobians"])
edits = sorted((root / "work" / "edited").glob("lens.J.*.pt"))
for p in edits:
    L = int(p.stem.split(".")[-1])
    J[L] = torch.load(p, map_location="cpu", weights_only=True).float().contiguous()
out = root / "lens" / "jl50W_jlens_n950.pt"
torch.save({"parameters": {"jacobians": J}, "source_layers": src["source_layers"],
            "config": dict(src["config"], checkpoint_name="jl50W_jlens_n950")}, out)  # fmt: skip
h = hashlib.sha256(out.read_bytes()).hexdigest()
(root / "patch.json").write_text(json.dumps({"edited_layers": [int(p.stem.split(".")[-1]) for p in edits], "sha256": h}, indent=1))
print(json.dumps({"edited_layers": [int(p.stem.split(".")[-1]) for p in edits], "sha256": h}))
