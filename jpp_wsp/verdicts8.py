"""The verdicts of RULE8.md: the writer's patch of the 50% J++ lens (j50W) on the released model's held-out items, against its source
(j50V0) and the released model's own fitted J++ lens.

The final run (out8/final/) scored j50W, j50V0 and the logit lens; the 100% fit's run (out_fits/olmo-3-7b/) scored the fitted 100% J++
lens, Neuronpedia's J-lens and the logit lens on the same items, and experiment 3's run (out3/) jeeva's J-lens and the logit lens. The
logit lens checks that the runs rank alike. Secondary: every comparison again without the held-out items the 50% lens's expert
weights were fitted on (fitting_item_names of its stamp), since its source saw those.

    python jpp_wsp/verdicts8.py --new jpp_wsp/out8/final/olmo-3-7b --old <out_fits/olmo-3-7b> --out3 jpp_wsp/out3/olmo-3-7b \
        --stamp50 <olmo7b50pct_jpp_n64_stamp.json>
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from verdicts import MARGIN, TASKS, bootstrap_diff, item_hits, macro

PATCH, CONTROL, TARGET = "j50W_jpp_n64", "j50V0_jpp_n64", "olmo7b_jpp_n64"
ALSO = ["np_olmo-3-7b_jlens", "jeeva_Jall_main"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--out3", type=Path, required=True)
    ap.add_argument("--stamp50", type=Path, required=True)
    args = ap.parse_args()
    report, hits10 = {}, None
    for mode in ("filtered", "full"):
        new = pd.read_csv(args.new / f"readout_{mode}.csv")
        old = pd.read_csv(args.old / f"readout_{mode}.csv").replace({"lens": {"logit": "logit_100pct_run"}})
        e3 = pd.read_csv(args.out3 / f"readout_{mode}.csv").replace({"lens": {"logit": "logit_exp3_run"}})
        ranks = pd.concat([new, old, e3], ignore_index=True)
        for k in (1, 10):
            hits = item_hits(ranks, k)
            report[f"{mode}_macro_r@{k}"] = macro(hits).round(2).to_dict()
            if mode == "filtered" and k == 10:
                hits10 = hits
    both = hits10.dropna()
    report["n_items"] = {t: int(len(both.loc[t])) for t in TASKS}
    report["logit_item_agreement_100pct_run"] = float((both["logit"] == both["logit_100pct_run"]).mean())
    report["logit_item_agreement_exp3_run"] = float((both["logit"] == both["logit_exp3_run"]).mean())

    def verdicts(h, tag):
        helps, match = bootstrap_diff(h, PATCH, CONTROL), bootstrap_diff(h, PATCH, TARGET)
        report[f"{tag}patch_minus_j50V0"], report[f"{tag}patch_minus_target"] = helps, match
        if helps[0] >= MARGIN and helps[1] > 0:
            report[f"{tag}verdict_1"] = "the writer's edit helps"
        elif helps[2] < 0:
            report[f"{tag}verdict_1"] = "the writer's edit harms"
        else:
            report[f"{tag}verdict_1"] = "the writer's edit does not help"
        report[f"{tag}verdict_2"] = "matches the fitted 100% lens" if match[0] >= -MARGIN else "does not match the fitted 100% lens"
        for other in ALSO:
            report[f"{tag}patch_minus_{other}"] = bootstrap_diff(h, PATCH, other)

    verdicts(both, "")
    seen = set(json.loads(args.stamp50.read_text())["fitting_item_names"])
    unseen = both[~both.index.get_level_values("item").isin(seen)]
    report["unseen_n_items"] = {t: int(len(unseen.loc[t])) if t in unseen.index.get_level_values("eval") else 0 for t in TASKS}
    report["unseen_filtered_macro_r@10"] = macro(unseen).round(2).to_dict()
    verdicts(unseen, "unseen_")
    swap = pd.read_csv(args.new / "probe_swap_best_scale.csv")
    report["probe_swap"] = swap[["lens", "scale", "top1_hits", "top1_trials", "top1_rate", "top5_rate"]].to_dict(orient="records")
    (args.new.parent / "verdicts8.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
