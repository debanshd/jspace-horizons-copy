"""Experiment 11 (RULE11.md), a copy of wsp6/kernel_setup.py with the pod path. Run first in the writer's Jupyter kernel on the CPU pod: the dspy-wsp kernel API over the lens and the two checkpoints.

NAMES, SHAPES, load(name), load_original(name), save_edit(name, tensor), drop_edit(name), edited(), tok. Lens tensors are lens.J.<layer>
(editable); the checkpoints' tensors are m100.<name> and m50.<name> (read only). CPU only: the GPU belongs to the forward-pass tool.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch: the kernel never sees the GPU

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402, F401  (for the writer)
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

torch.set_grad_enabled(False)
ROOT = Path("/workspace/wsp11")
WORK = ROOT / "work"
EDITED = WORK / "edited"
EDITED.mkdir(parents=True, exist_ok=True)
_CFG = json.loads((ROOT / "kernel_paths.json").read_text())  # {"lens0": ..., "m100": dir, "m50": dir}
_LENS0 = torch.load(_CFG["lens0"], map_location="cpu", weights_only=True, mmap=True)["parameters"]["jacobians"]
_CK = {}
for _tag in ("m100", "m50"):
    _idx = json.loads((Path(_CFG[_tag]) / "model.safetensors.index.json").read_text())["weight_map"]
    _CK[_tag] = {n: str(Path(_CFG[_tag]) / f) for n, f in _idx.items()}

SHAPES = {f"lens.J.{L}": tuple(J.shape) for L, J in sorted(_LENS0.items())}
for _tag, _m in _CK.items():
    for _n, _f in _m.items():
        with safe_open(_f, framework="pt") as _h:
            SHAPES[f"{_tag}.{_n}"] = tuple(_h.get_slice(_n).get_shape())
NAMES = sorted(SHAPES)


def _orig(name):
    if name.startswith("lens.J."):
        return _LENS0[int(name.rsplit(".", 1)[1])].float().clone()
    tag, n = name.split(".", 1)
    with safe_open(_CK[tag][n], framework="pt") as h:
        return h.get_tensor(n).float()


def load_original(name):
    """the original tensor, float32"""
    return _orig(name)


def load(name):
    """your current edit of a lens tensor if there is one, else the original, float32"""
    p = EDITED / f"{name}.pt"
    return torch.load(p, weights_only=True).float() if p.exists() else _orig(name)


def save_edit(name, tensor):
    """save an edit of a lens tensor (lens.J.<layer>); the checkpoints' weights are read only"""
    if not name.startswith("lens.J."):
        raise ValueError(f"{name} is out of scope: only the lens tensors lens.J.<layer> can be edited")
    t = torch.as_tensor(tensor).float()
    o = _orig(name)
    if tuple(t.shape) != tuple(o.shape):
        raise ValueError(f"shape {tuple(t.shape)}, expected {tuple(o.shape)}")
    c = float((t * o).sum() / (o * o).sum())
    if float((t - c * o).norm() / t.norm().clamp_min(1e-30)) < 1e-6:
        raise ValueError("refused: the edit only multiplies the whole tensor by a constant")
    torch.save(t.contiguous(), EDITED / f"{name}.pt")
    return f"saved {name}"


def drop_edit(name):
    p = EDITED / f"{name}.pt"
    if p.exists():
        p.unlink()
    return f"dropped {name}"


def edited():
    """the names of the lens tensors you have edited"""
    return sorted(p.stem for p in EDITED.glob("lens.J.*.pt"))


from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(_CFG["m50"])
print(f"kernel ready: {len(NAMES)} tensors ({len(_LENS0)} lens matrices), {len(edited())} edits")
