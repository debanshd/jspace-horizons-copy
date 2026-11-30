"""Experiment 6's forward-pass tool (RULE6.md), on the pod: the 50% model loaded once, the readout residuals of the practice and
validation items recorded once, and every lens then scored on them exactly as the harness's ReadoutEvalRunner.run scores it (one
item at a time through model.unembed, Readout Filtering's exclusions, min rank over each intermediate's candidates).

Startup also checks the scorer against the harness: V0 and the logit lens are scored on the held-out items by this code and by
run_cli.py evaluate on the same GPU, and the ranks must agree. Then requests are served from <root>/queue: req_<k>.json in,
resp_<k>.json out (a "text" for the writer, and "counted": whether it used up a pass).

Run from a jpp_lens checkout at d7efc0d, in its environment:
    uv run python forward_server.py --root /root/wsp6 --jpp-evals <PR 18 jpp_evals> --lens0 <olmo7b_jpp_n64.pt> --correctness <csv>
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
MODEL_KEY, HF_NAME = "olmo-3-7b-50pct", "allenai/Olmo-3-1025-7B"
KS = (1, 10)
SEED, HOLDOUT = 0, 0.25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--jpp-evals", type=Path, required=True)
    ap.add_argument("--lens0", type=Path, required=True, help="V0, named wspV0_jpp_n64.pt: the harness names a lens by its file stem")
    ap.add_argument("--correctness", type=Path, required=True, help="the 50% fit's model_correctness.csv")
    args = ap.parse_args()
    sys.path.insert(0, str(args.jpp_evals))
    # the checkout's scripts/ (jpp_cli.py) explicitly: run_cli adds it on import, but the import sorter puts jpp_cli first
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import jpp_cli  # noqa: E402
    import pandas as pd  # noqa: E402
    import run_cli  # noqa: E402  (puts the checkout's scripts/ on the path)
    import torch  # noqa: E402
    from lens_evals.readout_evals.readout_eval_items import (  # noqa: E402
        MACRO_EVALS,
        READOUT_EVALS_DATA_DIR,
        load_readout_eval_items,
        load_recipe_items,
        non_semantic_token_ids,
    )
    from lens_evals.readout_evals.readout_evals import min_rank_over_candidates  # noqa: E402
    from workspace_lens.lenses.base_lens import BaseLens  # noqa: E402
    from workspace_lens.utils import masked_lens_logits, token_id_mask_Bool_V, vocab_size_of  # noqa: E402

    root = args.root
    (root / "queue").mkdir(parents=True, exist_ok=True)
    log = open(root / "forward_server.log", "a")

    def say(*a):
        print(time.strftime("%H:%M:%S"), *a, file=log, flush=True)

    run_cli.MODEL_KEY = MODEL_KEY
    model = run_cli.load_model(argparse.Namespace(hf_model_name=HF_NAME))
    say("model loaded")
    runner = jpp_cli.readout_runner(model, layers=LAYERS, max_seq_len=jpp_cli.RECIPE_READOUT_MAX_SEQ_LEN)
    excluded = non_semantic_token_ids(model.tokenizer, vocab_size=vocab_size_of(model), items=load_readout_eval_items(READOUT_EVALS_DATA_DIR))
    mask = token_id_mask_Bool_V(frozenset(int(i) for i in excluded), vocab_size_of(model))

    # the splits: the regular evals' fit:0 and held-out:0 over the items the 50% model gets right; the failures; then the practice
    # pool (fit:0 and failures) split 75/25 into practice and validation, stratified by task and correctness
    correct = runner.scoreable_items(load_recipe_items(data_dir=READOUT_EVALS_DATA_DIR, correctness_csv=str(args.correctness), hf_model_name=HF_NAME))
    fit = jpp_cli.select_items(correct, "fit:0", fit_fraction=0.2)
    held = jpp_cli.select_items(correct, "held-out:0", fit_fraction=0.2)
    grades = pd.read_csv(args.correctness)
    failed_keys = {(r["eval"], r["item"]) for _, r in grades.iterrows() if not pd.isna(r[HF_NAME]) and not bool(r[HF_NAME])}
    every = load_readout_eval_items(READOUT_EVALS_DATA_DIR, slugs=MACRO_EVALS)
    failures = runner.scoreable_items([it for it in every if (it.eval_slug, it.name) in failed_keys])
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
    split = {"practice": practice, "validation": sorted(validation), "held_out": sorted(held_keys)}
    (root / "split.json").write_text(json.dumps(split, indent=1))
    say(f"items: practice {len(practice)}, validation {len(validation)}, held-out {len(held_keys)} (fit:0 {len(fit)}, failures {len(failures)})")
    pdir = root / "practice"
    pdir.mkdir(exist_ok=True)
    with open(pdir / "practice.jsonl", "w") as f:
        for k in practice:
            it, ok = pool[k]
            f.write(json.dumps({"id": k, "inputs": {"eval": it.eval_slug, "prompt": it.prompt},
                                "labels": {"intermediates": list(it.intermediates), "model_answers_correctly": ok}}) + "\n")  # fmt: skip

    # residuals at every item's readout position, recorded once
    def record(items):
        rr = runner.record_residuals(items, hf_model_name=HF_NAME)
        return {f"{e}/{n}": i for i, (e, n) in enumerate(rr.item_keys)}, rr

    pool_items = [pool[k][0] for k in sorted(pool)]
    pidx, prr = record(pool_items)
    hidx, hrr = record(held)
    say("residuals recorded")

    lens0 = BaseLens.load(str(args.lens0))
    J0 = {L: lens0.jacobians_L_dict_FN[L].float().cuda() for L in LAYERS}

    def edited_J():
        J = dict(J0)
        for p in sorted((root / "work" / "edited").glob("lens.J.*.pt")):
            L = int(p.stem.split(".")[-1])
            if L in J:
                J[L] = torch.load(p, map_location="cuda", weights_only=True).float()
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
                h = rr.residuals_L_dict_PN[L][[p]].float().cuda()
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

    # the scorer against the harness, on the held-out items, same GPU
    mine = {"wspV0_jpp_n64": score(Lens(J0), hrr, hidx, sorted(held_keys)), "logit": score(Logit(), hrr, hidx, sorted(held_keys))}
    check_csv = root / "check_harness_heldout.csv"
    if not check_csv.exists():
        subprocess.run(
            [sys.executable, str(args.jpp_evals / "run_cli.py"), "evaluate", "--model-key", MODEL_KEY, "--hf-model-name", HF_NAME,
             "--layers", ",".join(map(str, LAYERS)), "--lens", str(args.lens0), "logit",
             "--items", "held-out:0", "--correctness-csv", str(args.correctness), "--out", str(check_csv)],
            check=True, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    ref = pd.read_csv(check_csv)
    bad = 0
    for _, r in ref.iterrows():
        k = f"{r['eval']}/{r['item']}"
        if mine[r["lens"]][k]["ranks"][r["intermediate"]][int(r["layer"])] != int(r["rank"]):
            bad += 1
    say(f"scorer check against run_cli on the held-out items: {bad} of {len(ref)} ranks differ")
    if bad:
        raise SystemExit("the scorer does not reproduce the harness")
    for name in mine:
        say(f"held-out filtered r@10 of {name}: {macro(mine[name], sorted(held_keys), 10)[0]:.2f}")
    del mine
    (root / "READY").write_text("ready\n")

    passes = 0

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
            d = [res["edited"][x]["hit@10"] - res["original"][x]["hit@10"] for x in keys]
            mean = sum(d) / len(d)
            se = math.sqrt(sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) / len(d))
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
            "residual_layer<L>.pt: float32 [n_items, 4096], the 50% model's residual after block L at the item's readout position. "
            "candidate_ids: intermediate -> the token ids that count as a hit. The readout is model.unembed(J_L @ h): lm_head(final_norm(.)) "
            "of the 50% model, in bfloat16, with Readout Filtering excluding the ids in excluded_token_ids.json."
        )
        meta = {"ids": keys, "candidate_ids": [prr.candidate_ids_P_list[p] for p in rows], "layers": LAYERS, "note": note}
        (d / "meta.json").write_text(json.dumps(meta))
        if not (root / "work" / "excluded_token_ids.json").exists():
            (root / "work" / "excluded_token_ids.json").write_text(json.dumps(sorted(int(i) for i in excluded)))
        return {"text": f"READ pass {k}: residuals of {len(keys)} practice items at layers {LAYERS} in {d} (see meta.json).", "counted": True}

    def validate(req, k):
        keys = sorted(validation)
        res = {n: score(lens, prr, pidx, keys) for n, lens in (("original", Lens(J0)), ("edited", Lens(edited_J())))}
        d = [res["edited"][x]["hit@10"] - res["original"][x]["hit@10"] for x in keys]
        mean = sum(d) / len(d)
        se = math.sqrt(sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) / len(d))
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
