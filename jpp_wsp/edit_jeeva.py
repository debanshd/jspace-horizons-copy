"""Experiment 5 (RULE5.md): experiments 1 and 2's edits applied to jeeva2812's 100% J-lens, from weights alone.

Reuses the estimators of edit_lens.py (least squares) and edit_lens2.py (rotations) unchanged, plus A31: the least-squares output map
from block 31's reading matrices and lm_head diag(g) together, since this lens maps into the residual after block 30. Writes nine
lenses in the released J-lens format the harness reads (target_layer 30, float32), diagnostics.json and sha256.json.

    python jpp_wsp/edit_jeeva.py --lens <Jall_main.pt> --m100 <dir> --m50 <dir> --out <dir>
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_jall import SOURCE_SHA256, TARGET_LAYER  # noqa: E402
from edit_lens import CHUNK, READERS, Weights, input_map, output_map, ridge_solve, sha256  # noqa: E402
from edit_lens2 import input_rotation, output_rotation  # noqa: E402


def output_map_31(w100: Weights, w50: Weights) -> tuple[torch.Tensor, dict]:
    """A31 with M50 A31 ~= M100 over block 31's reading matrices and lm_head diag(g), each scaled by 1 / ||its 100% version||_F"""
    gram = cross = None
    res = ident = ref = 0.0
    pieces = [(w100.get(f"model.layers.31.{r}.weight"), w50.get(f"model.layers.31.{r}.weight")) for r in READERS]
    for a, b in pieces:  # a: 100%, b: 50%; here the 50% side is the one solved for, as in output_map
        s = a.norm()
        a, b = a / s, b / s
        g, c = b.T @ b, b.T @ a
        gram = g if gram is None else gram + g
        cross = c if cross is None else cross + c
    g100, g50 = w100.get("model.norm.weight"), w50.get("model.norm.weight")
    with safe_open(w100.root / w100.where["lm_head.weight"], framework="pt") as f100, safe_open(w50.root / w50.where["lm_head.weight"], framework="pt") as f50:
        u100, u50 = f100.get_slice("lm_head.weight"), f50.get_slice("lm_head.weight")
        vocab = u100.get_shape()[0]
        s = sum(float((u100[i : i + CHUNK].double() * g100).pow(2).sum()) for i in range(0, vocab, CHUNK)) ** 0.5
        for i in range(0, vocab, CHUNK):
            m100 = u100[i : i + CHUNK].double() * g100 / s
            m50 = u50[i : i + CHUNK].double() * g50 / s
            gram += m50.T @ m50
            cross += m50.T @ m100
        A = ridge_solve(gram, cross)
        for i in range(0, vocab, CHUNK):
            m100 = u100[i : i + CHUNK].double() * g100 / s
            m50 = u50[i : i + CHUNK].double() * g50 / s
            res += float((m50 @ A - m100).pow(2).sum())
            ident += float((m50 - m100).pow(2).sum())
            ref += float(m100.pow(2).sum())
    for a, b in pieces:
        sa = a.norm()
        a, b = a / sa, b / sa
        res += float((b @ A - a).pow(2).sum())
        ident += float((b - a).pow(2).sum())
        ref += float(a.pow(2).sum())
    return A, {"rel_residual_map": (res / ref) ** 0.5, "rel_residual_identity": (ident / ref) ** 0.5}


def save_legacy(J: dict[int, torch.Tensor], layers: list[int], name: str, out: Path) -> Path:
    """the released J-lens format of convert_jall.py, float32"""
    path = out / f"{name}.pt"
    torch.save(
        {
            "J": {L: J[L].float().contiguous() for L in layers},
            "source_layers": layers,
            "d_model": J[layers[0]].shape[0],
            "n_prompts": 0,
            "provenance": {"target_layer": TARGET_LAYER, "source": f"jeeva2812/olmo3-jlens-checkpoints@a661f25:Jall_main.pt, {name}"},
        },
        path,
    )
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lens", type=Path, required=True)
    ap.add_argument("--m100", type=Path, required=True)
    ap.add_argument("--m50", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if sha256(args.lens) != SOURCE_SHA256:
        raise SystemExit(f"{args.lens} is not the pinned Jall_main.pt")
    src = torch.load(args.lens, map_location="cpu", weights_only=True)
    layers = list(src["layers"])
    w100, w50 = Weights(args.m100), Weights(args.m50)

    A, d_A = output_map(w100, w50)
    Q, d_Q = output_rotation(w100, w50)
    A31, d_A31 = output_map_31(w100, w50)
    diag = {"output_least_squares": d_A, "output_rotation": d_Q, "output_block31_and_head": d_A31, "input": {}}
    print("output maps", json.dumps({k: diag[k] for k in list(diag)[:3]}), flush=True)

    names = ["jvL0", "jvL1", "jvL2", "jvL3", "jvL4", "jvL5", "jvR1", "jvR2", "jvR3"]
    # each layer's nine matrices go to disk as they are made (all nine lenses at once would be 9 GB in memory, the size that
    # overran this 15 GB machine in experiment 1); a layer whose shard exists is not recomputed
    shards = args.out / "shards"
    shards.mkdir(exist_ok=True)
    for L in layers:
        shard = shards / f"layer{L}.pt"
        if shard.exists():
            diag["input"][L] = torch.load(shard, weights_only=True)["diag"]
            continue
        B, d_B = input_map(w100, w50, L + 1)
        R, d_R = input_rotation(w100, w50, L + 1)
        diag["input"][L] = {"least_squares": d_B, "rotation": d_R}
        print(f"layer {L}", json.dumps(diag["input"][L]), flush=True)
        J = src["J"][L].double()
        edited = {
            "jvL0": J, "jvL1": A @ J @ B, "jvL2": A @ J, "jvL3": J @ B, "jvL4": A31 @ J @ B, "jvL5": A31 @ J,
            "jvR1": Q @ J @ R, "jvR2": Q @ J, "jvR3": J @ R,
        }  # fmt: skip
        torch.save({"J": {n: Jv.float() for n, Jv in edited.items()}, "diag": diag["input"][L]}, shard)
        del edited, B, R, J

    hashes = {}
    for n in names:
        jac = {L: torch.load(shards / f"layer{L}.pt", weights_only=True, mmap=True)["J"][n].clone() for L in layers}
        p = save_legacy(jac, layers, n, args.out)
        del jac
        hashes[f"{n}.pt"] = sha256(p)
        print(n, hashes[f"{n}.pt"], flush=True)
    (args.out / "diagnostics.json").write_text(json.dumps(diag, indent=1))
    (args.out / "sha256.json").write_text(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main()
