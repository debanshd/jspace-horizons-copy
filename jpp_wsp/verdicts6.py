"""The verdicts of RULE6.md: the writer's patch (wspW) on the 50% model's held-out items, against V0 and the fitted 50% lens.

The final run (out6/final/) scored wspW, V0 and the logit lens; experiments 1 and 2's run (out/) scored the fitted 50% lens, V0 to V3,
P1 to P3 and the logit lens on the same items. V0 and the logit lens, in both runs, check that the runs rank alike.

    python jpp_wsp/verdicts6.py --new jpp_wsp/out6/final/olmo-3-7b-50pct --old jpp_wsp/out/olmo-3-7b-50pct
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from verdicts import MARGIN, TARGET, TASKS, bootstrap_diff, item_hits, macro

PATCH, CONTROL = "wspW_jpp_n64", "wspV0_jpp_n64"
ALSO = ["wspV1_jpp_n64", "wspV2_jpp_n64", "wspP1_jpp_n64"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    args = ap.parse_args()
    report, hits10 = {}, None
    for mode in ("filtered", "full"):
        new = pd.read_csv(args.new / f"readout_{mode}.csv")
        old = pd.read_csv(args.old / f"readout_{mode}.csv")
        old["lens"] = old["lens"].replace({"logit": "logit_earlier_run", CONTROL: "wspV0_earlier_run"})
        ranks = pd.concat([new, old], ignore_index=True)
        for k in (1, 10):
            hits = item_hits(ranks, k)
            report[f"{mode}_macro_r@{k}"] = macro(hits).round(2).to_dict()
            if mode == "filtered" and k == 10:
                hits10 = hits
    both = hits10.dropna()
    report["n_items"] = {t: int(len(both.loc[t])) for t in TASKS}
    report["logit_item_agreement"] = float((both["logit"] == both["logit_earlier_run"]).mean())
    report["V0_item_agreement"] = float((both[CONTROL] == both["wspV0_earlier_run"]).mean())
    helps = bootstrap_diff(both, PATCH, CONTROL)
    match = bootstrap_diff(both, PATCH, TARGET)
    report["patch_minus_V0"] = helps
    report["patch_minus_target"] = match
    if helps[0] >= MARGIN and helps[1] > 0:
        report["verdict_1"] = "the writer's edit helps"
    elif helps[2] < 0:
        report["verdict_1"] = "the writer's edit harms"
    else:
        report["verdict_1"] = "the writer's edit does not help"
    report["verdict_2"] = "matches the fitted lens" if match[0] >= -MARGIN else "does not match the fitted lens"
    for other in ALSO:
        report[f"patch_minus_{other}"] = bootstrap_diff(both, PATCH, other)
    swap = pd.read_csv(args.new / "probe_swap_best_scale.csv")
    report["probe_swap"] = swap[["lens", "scale", "top1_hits", "top1_trials", "top1_rate", "top5_rate"]].to_dict(orient="records")
    (args.new.parent / "verdicts6.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
