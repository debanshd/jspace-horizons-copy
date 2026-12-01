"""Experiment 11 (RULE11.md): a copy of wsp8/forward_server.py; the scorer check compares only the lenses this run has.

Experiment 8's forward-pass tool (RULE8.md): experiment 7's (wsp7/forward_server.py) for the released model, its grading and
its splits. Experiment 7's docstring:

Experiment 6's server (wsp6/forward_server.py), split into a GPU and a CPU mode.

--mode record (GPU pod): the 50% model on the GPU; the splits and practice file (as in experiment 6); the readout residuals of the
practice, validation and held-out items, saved to the volume; and the scorer checked against the harness's run_cli on the held-out
items (it must agree exactly on the GPU). Writes RECORDED.
--mode serve (CPU pod): the 50% model on the CPU for its final norm and LM head only, the saved residuals, the scorer compared with
the GPU ranks (the share that differ is logged; CPU arithmetic can move a rank), then requests from <root>/queue as in experiment 6.

Run from a jpp_lens checkout at d7efc0d, in its environment:
    uv run python forward_server.py --mode record|serve --root /workspace/wsp11 --jpp-evals <dir> --lens0 <npV0_jlens.pt> --correctness <csv>
"""

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

LAYERS = [4, 8, 12, 16, 20, 24, 28]
MODEL_KEY, HF_NAME, REVISION = "olmo-3-7b", "allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"  # the released model
KS = (1, 10)
SEED, HOLDOUT = 0, 0.25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["record", "serve"], required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--jpp-evals", type=Path, required=True)
    ap.add_argument("--lens0", type=Path, required=True, help="the source lens in the harness's format; its stem names it")
    ap.add_argument("--correctness", type=Path, required=True, help="the 100% fit's model_correctness.csv")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for serve mode (0: torch's default)")
    args = ap.parse_args()
    sys.path.insert(0, str(args.jpp_evals))
    sys.path.insert(0, str(Path.cwd() / "scripts"))  # jpp_cli.py; see wsp6/forward_server.py
    import jlens  # noqa: E402
    import jpp_cli  # noqa: E402
    import pandas as pd  # noqa: E402
    import run_cli  # noqa: E402
    import torch  # noqa: E402
    import transformers  # noqa: E402
    from lens_evals.readout_evals.readout_eval_items import (  # noqa: E402
        MACRO_EVALS,
        READOUT_EVALS_DATA_DIR,
        load_readout_eval_items,
        load_recipe_items,
        non_semantic_token_ids,
    )
    from lens_evals.readout_evals.readout_evals import ReadoutResiduals, min_rank_over_candidates  # noqa: E402
    from workspace_lens.lenses.base_lens import BaseLens  # noqa: E402
    from workspace_lens.utils import masked_lens_logits, token_id_mask_Bool_V, vocab_size_of  # noqa: E402

    root = args.root
    (root / "queue").mkdir(parents=True, exist_ok=True)
    log = open(root / f"forward_server_{args.mode}.log", "a")

    def say(*a):
        print(time.strftime("%H:%M:%S"), *a, file=log, flush=True)

    name0 = args.lens0.stem
    if args.mode == "record":
        run_cli.MODEL_KEY = MODEL_KEY
        model = run_cli.load_model(argparse.Namespace(hf_model_name=HF_NAME))
        dev = "cuda"
    else:
        if args.threads:
            torch.set_num_threads(args.threads)
        hf = transformers.AutoModelForCausalLM.from_pretrained(HF_NAME, revision=REVISION, dtype=torch.bfloat16)
        model = jlens.from_hf(hf, transformers.AutoTokenizer.from_pretrained(HF_NAME, revision=REVISION))
        dev = "cpu"
    say(f"model loaded on {dev}")
    excluded = non_semantic_token_ids(model.tokenizer, vocab_size=vocab_size_of(model), items=load_readout_eval_items(READOUT_EVALS_DATA_DIR))
    mask = token_id_mask_Bool_V(frozenset(int(i) for i in excluded), vocab_size_of(model))
    every = {f"{it.eval_slug}/{it.name}": it for it in load_readout_eval_items(READOUT_EVALS_DATA_DIR, slugs=MACRO_EVALS)}

    if args.mode == "record":
        # experiment 6's splits, unchanged (wsp6/forward_server.py)
        runner = jpp_cli.readout_runner(model, layers=LAYERS, max_seq_len=jpp_cli.RECIPE_READOUT_MAX_SEQ_LEN)
        correct = runner.scoreable_items(load_recipe_items(data_dir=READOUT_EVALS_DATA_DIR, correctness_csv=str(args.correctness), hf_model_name=HF_NAME))
        fit = jpp_cli.select_items(correct, "fit:0", fit_fraction=0.2)
        held = jpp_cli.select_items(correct, "held-out:0", fit_fraction=0.2)
        grades = pd.read_csv(args.correctness)
        failed_keys = {(r["eval"], r["item"]) for _, r in grades.iterrows() if not pd.isna(r[HF_NAME]) and not bool(r[HF_NAME])}
        failures = runner.scoreable_items([it for it in every.values() if (it.eval_slug, it.name) in failed_keys])
        key = lambda it: f"{it.eval_slug}/{it.name}"  # noqa: E731
        held_keys = {key(it) for it in held}
        pool = {key(it): (it, True) for it in fit} | {key(it): (it, False) for it in failures}
        assert not (set(pool) & held_keys), "practice overlaps the final evaluation"
        rng = random.Random(SEED)
        strata = {}
        for k, (it, ok) in sorted(pool.items()):
            strata.setdefault((it.eval_slug, ok), []).append(k)
        validation = set()
        for ks in strata.values():
            rng.shuffle(ks)
            validation |= set(ks[: round(HOLDOUT * len(ks))])
        practice = sorted(set(pool) - validation)
        split = {"practice": practice, "validation": sorted(validation), "held_out": sorted(held_keys),
                 "correct": {k: ok for k, (_, ok) in pool.items()}}  # fmt: skip
        (root / "split.json").write_text(json.dumps(split, indent=1))
        say(f"items: practice {len(practice)}, validation {len(validation)}, held-out {len(held_keys)}")
        (root / "practice").mkdir(exist_ok=True)
        with open(root / "practice" / "practice.jsonl", "w") as f:
            for k in practice:
                it, ok = pool[k]
                f.write(json.dumps({"id": k, "inputs": {"eval": it.eval_slug, "prompt": it.prompt},
                                    "labels": {"intermediates": list(it.intermediates), "model_answers_correctly": ok}}) + "\n")  # fmt: skip
        runner.record_residuals([pool[k][0] for k in sorted(pool)], hf_model_name=HF_NAME).save(root / "residuals_pool.pt")
        runner.record_residuals(held, hf_model_name=HF_NAME).save(root / "residuals_held.pt")
        say("residuals recorded and saved")
    split = json.loads((root / "split.json").read_text())
    practice, validation, held_keys = split["practice"], set(split["validation"]), split["held_out"]
    prr, hrr = ReadoutResiduals.load(root / "residuals_pool.pt"), ReadoutResiduals.load(root / "residuals_held.pt")
    pidx = {f"{e}/{n}": i for i, (e, n) in enumerate(prr.item_keys)}
    hidx = {f"{e}/{n}": i for i, (e, n) in enumerate(hrr.item_keys)}

    lens0 = BaseLens.load(str(args.lens0))
    J0 = {L: lens0.jacobians_L_dict_FN[L].float().to(dev) for L in LAYERS}

    def edited_J():
        J = dict(J0)
        for p in sorted((root / "work" / "edited").glob("lens.J.*.pt")):
            L = int(p.stem.split(".")[-1])
            if L in J:
                J[L] = torch.load(p, map_location=dev, weights_only=True).float()
        return J

    class Lens:  # the harness's JacobianLens.transport, over a given dict of matrices
        def __init__(self, J):
            self.J = J

        def transport(self, h, layer):
            return h @ self.J[layer].T

    class Logit:
        def transport(self, h, layer):
            return h

    @torch.no_grad()
    def score(lens, rr, idx, keys):
        """per item: {"ranks": {intermediate: {layer: rank}}, "hit@1", "hit@10"}, as ReadoutEvalRunner.run with Readout Filtering"""
        out = {}
        for k in keys:
            p = idx[k]
            cands = rr.candidate_ids_P_list[p]
            ranks = {i: {} for i in cands}
            for L in LAYERS:
                h = rr.residuals_L_dict_PN[L][[p]].float().to(dev)
                logits = masked_lens_logits(model, lens, h, L, mask)[0].cpu()
                for i, ids in cands.items():
                    ranks[i][L] = min_rank_over_candidates(logits, ids)
            best = {i: min(r.values()) for i, r in ranks.items()}
            out[k] = {"ranks": ranks} | {f"hit@{q}": sum(b <= q for b in best.values()) / len(best) for q in KS}
        return out

    def macro(res, keys, q):
        by = {}
        for k in keys:
            by.setdefault(k.split("/")[0], []).append(res[k][f"hit@{q}"])
        return 100 * sum(sum(v) / len(v) for v in by.values()) / len(by), {t: round(100 * sum(v) / len(v), 1) for t, v in by.items()}

    # the scorer against the harness's GPU ranks on the held-out items
    mine = {name0: score(Lens(J0), hrr, hidx, held_keys), "logit": score(Logit(), hrr, hidx, held_keys)}
    check_csv = root / "check_harness_heldout.csv"
    if args.mode == "record":
        subprocess.run(
            [sys.executable, str(args.jpp_evals / "run_cli.py"), "evaluate", "--model-key", MODEL_KEY, "--hf-model-name", HF_NAME,
             "--layers", ",".join(map(str, LAYERS)), "--lens", str(args.lens0), "logit",
             "--items", "held-out:0", "--correctness-csv", str(args.correctness), "--out", str(check_csv)],
            check=True, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    ref = pd.read_csv(check_csv)
    # a reused check file holds an earlier source lens's ranks: compare only the lenses scored here (the logit lens)
    ref = ref[ref["lens"].isin(list(mine))]
    bad = sum(mine[r["lens"]][f"{r['eval']}/{r['item']}"]["ranks"][r["intermediate"]][int(r["layer"])] != int(r["rank"]) for _, r in ref.iterrows())
    say(f"scorer on {dev} against the harness's GPU ranks on the held-out items: {bad} of {len(ref)} ranks differ")
    for n in mine:
        say(f"held-out filtered r@10 of {n} on {dev}: {macro(mine[n], held_keys, 10)[0]:.2f}")
    if args.mode == "record":
        if bad:
            raise SystemExit("the GPU scorer does not reproduce the harness")
        (root / "RECORDED").write_text("recorded\n")
        return
    del mine
    (root / "READY").write_text("ready\n")

    passes = 0

    def paired(res, keys):
        d = [res["edited"][x]["hit@10"] - res["original"][x]["hit@10"] for x in keys]
        mean = sum(d) / len(d)
        se = math.sqrt(sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) / len(d))
        return d, mean, se

    def readout(req, k):
        which = req.get("model", "both")
        keys = req.get("problems") or practice
        unknown = [x for x in keys if x not in practice]
        if unknown:
            return {"text": f"Not practice ids: {unknown[:5]}. Use ids from practice.jsonl.", "counted": False}
        lenses = {"original": Lens(J0), "edited": Lens(edited_J())}
        names = ["original", "edited"] if which == "both" else [which]
        res = {n: score(lenses[n], prr, pidx, keys) for n in names}
        lines = [f"READOUT pass {k}: {len(keys)} practice items, Readout Filtering on, layers {LAYERS}."]
        for n in names:
            for q in KS:
                m, per = macro(res[n], keys, q)
                lines.append(f"  {n}: macro recall@{q} {m:.1f} (per task {per})")
        if which == "both":
            d, mean, se = paired(res, keys)
            lines.append(f"  paired item-level difference in hit@10, edited - original: {100 * mean:+.1f} points, SE {100 * se:.1f}; "
                         f"{sum(v > 0 for v in d)} items improved, {sum(v < 0 for v in d)} worsened")  # fmt: skip
        out = root / "work" / f"pass_{k}.json"
        out.write_text(json.dumps({n: res[n] for n in names}))
        lines.append(f"  per-item ranks (intermediate -> layer -> rank) and hits: {out}")
        return {"text": "\n".join(lines), "counted": True}

    def read(req, k):
        keys = req.get("problems") or practice
        unknown = [x for x in keys if x not in practice]
        if unknown:
            return {"text": f"Not practice ids: {unknown[:5]}.", "counted": False}
        d = root / "work" / f"read_{k}"
        d.mkdir(parents=True, exist_ok=True)
        rows = [pidx[x] for x in keys]
        for L in LAYERS:
            torch.save(prr.residuals_L_dict_PN[L][rows].float().cpu().clone(), d / f"residual_layer{L}.pt")
        note = (
            "residual_layer<L>.pt: float32 [n_items, 4096], the released model's residual after block L at the item's readout position. "
            "candidate_ids: intermediate -> the token ids that count as a hit. The readout is model.unembed(J_L @ h): lm_head(final_norm(.)) "
            "of the released model, in bfloat16, with Readout Filtering excluding the ids in excluded_token_ids.json."
        )
        meta = {"ids": keys, "candidate_ids": [prr.candidate_ids_P_list[p] for p in rows], "layers": LAYERS, "note": note}
        (d / "meta.json").write_text(json.dumps(meta))
        if not (root / "work" / "excluded_token_ids.json").exists():
            (root / "work" / "excluded_token_ids.json").write_text(json.dumps(sorted(int(i) for i in excluded)))
        return {"text": f"READ pass {k}: residuals of {len(keys)} practice items at layers {LAYERS} in {d} (see meta.json).", "counted": True}

    def validate(req, k):
        keys = sorted(validation)
        res = {n: score(lens, prr, pidx, keys) for n, lens in (("original", Lens(J0)), ("edited", Lens(edited_J())))}
        _, mean, se = paired(res, keys)
        lines = [f"VALIDATION pass {k}: {len(keys)} held-out validation items (aggregate only)."]
        for n in res:
            lines.append(f"  {n}: macro recall@10 {macro(res[n], keys, 10)[0]:.1f}, recall@1 {macro(res[n], keys, 1)[0]:.1f}")
        lines.append(f"  paired difference in hit@10, edited - original: {100 * mean:+.1f} points, SE {100 * se:.1f}")
        return {"text": "\n".join(lines), "counted": True}

    handlers = {"readout": readout, "read": read, "validation": validate}
    while True:
        for req_path in sorted((root / "queue").glob("req_*.json")):
            k = int(req_path.stem.split("_")[1])
            resp = root / "queue" / f"resp_{k}.json"
            if resp.exists():
                continue
            try:
                req = json.loads(req_path.read_text())
                if "file" in req:
                    req = json.loads(Path(req["file"]).read_text())
                h = handlers.get(req.get("type"))
                out = h(req, passes + 1) if h else {"text": f"Unknown type {req.get('type')!r}: use readout, read or validation.", "counted": False}
            except Exception as e:  # a failed request does not count
                out = {"text": f"The request failed: {type(e).__name__}: {e}", "counted": False}
            if out["counted"]:
                passes += 1
            say(f"req {k}: {str(req)[:200]} -> counted {out['counted']}")
            resp.write_text(json.dumps(out))
        time.sleep(1)


if __name__ == "__main__":
    main()
