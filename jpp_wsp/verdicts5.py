"""The verdicts of RULE5.md: jeeva2812's J-lens transported to the 50% checkpoint, against its unedited self and the fitted 50% lens.

The new run (out5/) scored the nine jeeva-derived lenses and the logit lens. Experiments 1 and 2's run (out/) scored the fitted 50%
lens, V0 to V3, P1 to P3 and the logit lens on the same items. The logit lens, in both, checks that the two runs rank alike.

    python jpp_wsp/verdicts5.py --new jpp_wsp/out5/olmo-3-7b-50pct --old jpp_wsp/out/olmo-3-7b-50pct
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from verdicts import MARGIN, TARGET, TASKS, bootstrap_diff, item_hits, macro

CONTROL = "jvL0"
PRIMARIES = ["jvL1", "jvR1"]
ALSO = ["jvL2", "jvL3", "jvL4", "jvL5", "jvR2", "jvR3", "wspV0_jpp_n64", "wspV1_jpp_n64", "wspV2_jpp_n64", "wspP1_jpp_n64"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    args = ap.parse_args()
    report = {}
    hits10 = None
    for mode in ("filtered", "full"):
        new = pd.read_csv(args.new / f"readout_{mode}.csv")
        old = pd.read_csv(args.old / f"readout_{mode}.csv")
        old["lens"] = old["lens"].replace({"logit": "logit_earlier_run"})
        ranks = pd.concat([new, old], ignore_index=True)
        for k in (1, 10):
            hits = item_hits(ranks, k)
            report[f"{mode}_macro_r@{k}"] = macro(hits).round(2).to_dict()
            if mode == "filtered" and k == 10:
                hits10 = hits
    both = hits10.dropna()
    report["n_items"] = {t: int(len(both.loc[t])) for t in TASKS}
    report["logit_item_agreement"] = float((both["logit"] == both["logit_earlier_run"]).mean())
    for p in PRIMARIES:
        helps = bootstrap_diff(both, p, CONTROL)
        match = bootstrap_diff(both, p, TARGET)
        report[f"{p}_minus_{CONTROL}"] = helps
        report[f"{p}_minus_target"] = match
        if helps[0] >= MARGIN and helps[1] > 0:
            v1 = "the edit helps"
        elif helps[2] < 0:
            v1 = "the edit harms"
        else:
            v1 = "the edit does not help"
        report[f"{p}_verdict_1"] = v1
        report[f"{p}_verdict_2"] = "matches the fitted lens" if match[0] >= -MARGIN else "does not match the fitted lens"
    for other in ALSO:
        report[f"jvL1_minus_{other}"] = bootstrap_diff(both, "jvL1", other)
    report[f"{CONTROL}_minus_target"] = bootstrap_diff(both, CONTROL, TARGET)
    swap = pd.read_csv(args.new / "probe_swap_best_scale.csv")
    report["probe_swap"] = swap[["lens", "scale", "top1_hits", "top1_trials", "top1_rate", "top5_rate"]].to_dict(orient="records")
    (args.new.parent / "verdicts5.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
