# Experiment 4: what the lenses read on the 50% model's failures, and whether the 100% model gets those items right

Written 29 Nov 2026, before the run. Descriptive: no verdicts.

## Items

The readout items the 50% checkpoint answers wrongly in its own recorded grading (`inputs/model_correctness.csv`, the 50% J++ fit's):
245 items, 79 multihop, 91 multilingual and 75 poetry. Typo and association are not graded, so they have no failures. The regular
evals score only items the model gets right. Here `inputs_failures/model_correctness.csv` is the same file with the 50% column
flipped (failures True, successes and ungraded items False), so the harness's own correctness filter keeps exactly the failures.
They are scored with `--items all`, since a held-out split is not needed: the native lens's expert weights were fitted on a split of
the items the 50% model got right, so none of these. The harness drops items with no single-token intermediate and reports them.

## Readouts

On the 50% model (`stage1-step725000`), at the seven layers 4 to 28, with Readout Filtering on and over the full vocabulary:
- the native lens, `olmo7b50pct_jpp_n64`: the 50% checkpoint's own fitted J++ lens;
- the transported lenses of experiments 1 and 2: V0 (the 100% lens as is), V1 to V3, and P1 to P3;
- the logit lens.

Per item and lens: the intermediate's best rank over the layers and the layer it is reached at, and hit@1 and hit@10.

## 100% correctness

The 100% model's grading of the same items and prompts, recorded by the 100% J++ fit (`inputs100/model_correctness.csv`; the same
harness, items and prompt files). Of the 245 failures, the 100% model gets 43 right (multihop 10, multilingual 22, poetry 11). A flag
marks the items in the split the 100% lens's expert weights were fitted on (`fitting_item_names` of its stamp): the transported
lenses have seen those.

## Outputs

`out4/olmo-3-7b-50pct/`: the harness's rank tables; `failures_by_item.csv`, one row per item and lens with the 100% correctness and
the flag; `failures_summary.csv`, recall@1 and @10 per lens, by task and by the 100% model's correctness.
