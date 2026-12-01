"""The verdicts of RULE11.md: the writer's patch of the converged 50% J-lens (jl50W) on the released model's held-out items, against its
source (jl50V0) and Neuronpedia's J-lens of the released model (npV0_jlens), all scored in the final run (out11/final/). Reported beside
them, from earlier runs on the same items: the released model's n64 J++ lens (the 100% fit's run) and experiment 8's patch (out8/),
with the logit lens as the check across runs.

    python jpp_wsp/verdicts11.py --new jpp_wsp/out11/final/olmo-3-7b --old <out_fits/olmo-3-7b> --out8 jpp_wsp/out8/final/olmo-3-7b
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from verdicts import MARGIN, TASKS, bootstrap_diff, item_hits, macro

PATCH, SOURCE, TARGET = "jl50W_jlens_n950", "jl50V0_jlens_n950", "npV0_jlens"
ALSO = ["olmo7b_jpp_n64", "j50W_jpp_n64"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--out8", type=Path, required=True)
    args = ap.parse_args()
    report, hits10 = {}, None
    for mode in ("filtered", "full"):
        new = pd.read_csv(args.new / f"readout_{mode}.csv")
        old = pd.read_csv(args.old / f"readout_{mode}.csv")
        old = old[old["lens"].isin(["olmo7b_jpp_n64", "logit"])].replace({"lens": {"logit": "logit_100pct_run"}})
        e8 = pd.read_csv(args.out8 / f"readout_{mode}.csv")
        e8 = e8[e8["lens"].isin(["j50W_jpp_n64", "logit"])].replace({"lens": {"logit": "logit_exp8_run"}})
        ranks = pd.concat([new, old, e8], ignore_index=True)
        for k in (1, 10):
            hits = item_hits(ranks, k)
            report[f"{mode}_macro_r@{k}"] = macro(hits).round(2).to_dict()
            if mode == "filtered" and k == 10:
                hits10 = hits
    both = hits10.dropna()
    report["n_items"] = {t: int(len(both.loc[t])) for t in TASKS}
    report["logit_item_agreement_100pct_run"] = float((both["logit"] == both["logit_100pct_run"]).mean())
    report["logit_item_agreement_exp8_run"] = float((both["logit"] == both["logit_exp8_run"]).mean())
    helps, match = bootstrap_diff(both, PATCH, SOURCE), bootstrap_diff(both, PATCH, TARGET)
    report["patch_minus_source"], report["patch_minus_target"] = helps, match
    report["source_minus_target"] = bootstrap_diff(both, SOURCE, TARGET)
    if helps[0] >= MARGIN and helps[1] > 0:
        report["verdict_1"] = "the writer's edit helps"
    elif helps[2] < 0:
        report["verdict_1"] = "the writer's edit harms"
    else:
        report["verdict_1"] = "the writer's edit does not help"
    report["verdict_2"] = "matches Neuronpedia's J-lens" if match[0] >= -MARGIN else "does not match Neuronpedia's J-lens"
    for other in ALSO:
        report[f"patch_minus_{other}"] = bootstrap_diff(both, PATCH, other)
    swap = pd.read_csv(args.new / "probe_swap_best_scale.csv")
    report["probe_swap"] = swap[["lens", "scale", "top1_hits", "top1_trials", "top1_rate", "top5_rate"]].to_dict(orient="records")
    (args.new.parent / "verdicts11.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
