"""Experiment 4's tables (RULE4.md): per item and lens, what the lenses read on the 50% model's failures, beside whether the 100%
model gets the same item right.

failures_by_item.csv: one row per (mode, eval, item, lens): the intermediate(s), the best rank over the seven layers and its layer
(the best intermediate's, for items with several), hit@1 and hit@10 (the harness's item recall: the fraction of the item's
intermediates in the top k), the 100% model's correctness and whether the item is in the 100% lens's fitting split.
failures_summary.csv: recall@1 and @10 per (mode, lens), over all failures, per task, and split by the 100% model's correctness.

    python jpp_wsp/failures.py --out jpp_wsp/out4/olmo-3-7b-50pct --correct100 jpp_wsp/inputs100/model_correctness.csv \
        --stamp100 <olmo7b_jpp_n64_stamp.json>
"""

import argparse
import json
from pathlib import Path

import pandas as pd

MODEL = "allenai/Olmo-3-1025-7B"
LENS_ORDER = ["olmo7b50pct_jpp_n64", "wspV0_jpp_n64", "wspV1_jpp_n64", "wspV2_jpp_n64", "wspV3_jpp_n64",
              "wspP1_jpp_n64", "wspP2_jpp_n64", "wspP3_jpp_n64", "logit"]  # fmt: skip


def per_item(ranks: pd.DataFrame) -> pd.DataFrame:
    """best rank over layers per (eval, lens, item, intermediate), then per item: the best intermediate and the item's hits"""
    idx = ranks.groupby(["eval", "lens", "item", "intermediate"])["rank"].idxmin()
    best = ranks.loc[idx, ["eval", "lens", "item", "intermediate", "rank", "layer"]]
    rows = []
    for (ev, lens, item), g in best.groupby(["eval", "lens", "item"]):
        top = g.sort_values("rank").iloc[0]
        rows.append(
            {
                "eval": ev,
                "item": item,
                "lens": lens,
                "intermediates": "|".join(g["intermediate"]),
                "best_intermediate": top["intermediate"],
                "best_rank": int(top["rank"]),
                "best_layer": int(top["layer"]),
                "hit@1": float((g["rank"] <= 1).mean()),
                "hit@10": float((g["rank"] <= 10).mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--correct100", type=Path, required=True)
    ap.add_argument("--stamp100", type=Path, required=True)
    args = ap.parse_args()

    c100 = pd.read_csv(args.correct100)[["eval", "item", MODEL]].rename(columns={MODEL: "correct_100pct"})
    seen = set(json.loads(args.stamp100.read_text())["fitting_item_names"])
    tables = []
    for mode in ("filtered", "full"):
        t = per_item(pd.read_csv(args.out / f"readout_{mode}.csv")).assign(mode=mode)
        tables.append(t)
    by_item = pd.concat(tables, ignore_index=True).merge(c100, on=["eval", "item"], how="left")
    if by_item["correct_100pct"].isna().any():
        raise SystemExit("an item has no 100% grading")  # every failure was graded for both checkpoints
    by_item["in_100pct_lens_fit_split"] = by_item["item"].isin(seen)
    by_item["lens"] = pd.Categorical(by_item["lens"], LENS_ORDER, ordered=True)
    by_item = by_item.sort_values(["mode", "eval", "item", "lens"])
    cols = ["mode", "eval", "item", "lens", "correct_100pct", "in_100pct_lens_fit_split", "intermediates", "best_intermediate",
            "best_rank", "best_layer", "hit@1", "hit@10"]  # fmt: skip
    by_item[cols].to_csv(args.out / "failures_by_item.csv", index=False)

    summary = []
    for (mode, lens), g in by_item.groupby(["mode", "lens"], observed=True):
        groups = {"all": g} | {f"task={t}": x for t, x in g.groupby("eval")}
        groups |= {f"100pct_correct={c}": x for c, x in g.groupby("correct_100pct")}
        for name, x in groups.items():
            summary.append(
                {"mode": mode, "lens": lens, "group": name, "n_items": len(x),
                 "recall@1": round(100 * x["hit@1"].mean(), 1), "recall@10": round(100 * x["hit@10"].mean(), 1)}
            )  # fmt: skip
    s = pd.DataFrame(summary)
    s.to_csv(args.out / "failures_summary.csv", index=False)
    wide = s[s["mode"] == "filtered"].pivot(index="lens", columns="group", values="recall@10")
    print("filtered recall@10 on the 50% model's failures\n", wide.to_string())
    print("\nitems per group:", s[(s["mode"] == "filtered") & (s["lens"] == "logit")].set_index("group")["n_items"].to_dict())


if __name__ == "__main__":
    main()
