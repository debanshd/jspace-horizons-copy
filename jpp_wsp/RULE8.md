# Experiment 8: the writer recipe in reverse, from the 50% J++ lens to the released model

Written 30 Nov 2026, before the run.

## Question

Experiment 6 asked the writer to make the 100% J++ lens work on the 50% checkpoint. This asks the reverse: starting from the 50%
checkpoint's own J++ lens, `olmo-3-7b_n64/olmo7b50pct_jpp_n64.pt` (sha256 `58bc9076…44228e233`, called j50V0 here), make a
lens for the released model (`allenai/Olmo-3-1025-7B` at `a81bae4`) that scores higher on the J++ post's readout eval on that model.
The released model's own fitted J++ lens, `olmo7b_jpp_n64` (53.4 filtered recall@10 on its held-out split), is the target. It is
never on any pod the writer uses.

## Method: experiments 6 and 7, unchanged except

- **Direction**: the lens is j50V0, and the model it must read is the released checkpoint. The prompt is experiment 7's, with the
  lens paragraph and the direction swapped (`task_prompt8.txt`). The kernel names stay as they were: m100 is the released
  checkpoint, m50 the earlier one.
- **Items**: the released model's own grading (`inputs100/model_correctness.csv`, the 100% fit's). Practice and validation are its
  `fit:0` items plus the items it answers wrongly, split 75/25 by task and correctness, seed 0. The final evaluation is its
  `held-out:0`, the same 220 items the 100% lenses were scored on (experiment 3).
- **Pods**: as in experiment 7. A GPU pod (L40S) on the EU-NL-1 volume records the released model's residuals once and checks the
  scorer. The writer works on a CPU-only pod (without the volume, as no CPU pod could mount it), and an L40S does the final scoring.
- **Spending** stops at $25 of writer calls. The OpenRouter key has $29.81 left.

The writer, its budget (25 forward passes, 80 Python runs, 120 turns), the kernel API and rules, the pass types and the bootstrap are
those of RULE6.md.

## Verdicts (thresholds of experiments 1, 2, 6 and 7)

On the 220 held-out items of the released model, filtered macro recall@10, paired bootstrap (2000 resamples, seed 0). The patch,
j50V0 and the logit lens are scored on GPU. The target and Neuronpedia's J-lens come from the 100% fit's earlier run
(`olmo-3-7b_n64/out_fits/olmo-3-7b/`), with the logit lens as the check across runs.
1. **The writer's edit helps**: patch minus j50V0 is at least 2.0 points and its 95% interval lies above 0. Harms if it lies below 0.
2. **It matches the fitted 100% J++ lens**: within 2.0 points of it (53.4), or above it.

Reported without a verdict: probe-swap, the patch against Neuronpedia's J-lens (37.6) and jeeva's (42.5), and the split between
weight-only and label-fitted gains in the writer's own account. One caveat known now: the 50% lens's expert weights were fitted on
the 50% model's `fit:0` items, and some of those may be among the released model's held-out items. Those items are flagged, and the
verdicts are also reported without them.
