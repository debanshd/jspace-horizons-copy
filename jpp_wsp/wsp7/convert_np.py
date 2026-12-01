"""Experiment 7 (RULE7.md): Neuronpedia's OLMo 3 7B J-lens in the harness's lens format, float32, matrices unchanged, as npV0_jlens.pt.

Run in the harness's environment: uv run python convert_np.py <Olmo-3-1025-7B_jacobian_lens.pt> <out dir>
"""

import hashlib
import sys
from pathlib import Path

import torch
from workspace_lens.utils import load_legacy_format_lens

SOURCE_SHA256 = "0683d9725bc9c09881c56784ee1371956ad5793b41731ea1213f025757073183"

src, out = Path(sys.argv[1]), Path(sys.argv[2])
if hashlib.sha256(src.read_bytes()).hexdigest() != SOURCE_SHA256:
    raise SystemExit(f"{src} is not the pinned Neuronpedia lens")
lens = load_legacy_format_lens(str(src), "allenai/Olmo-3-1025-7B")
lens.config.checkpoint_name = "npV0_jlens"
path = out / "npV0_jlens.pt"
lens.save(str(path), dtype=torch.float32)
print("wrote", path, "layers", lens.source_layers, "sha256", hashlib.sha256(path.read_bytes()).hexdigest())
