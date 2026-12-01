# Experiments 9 and 10: the writer recipe on the converged J++ lenses, both directions

Written 1 Dec 2026, before either run.

## The lenses

From `debanshd/olmo-3-7b-jpp-lenses@29c0684` (public), fitted with the J++ recipe until Neuronpedia's convergence rule stopped them:
- `released/jpp_conv650/olmo7b_jpp_n650.pt` (sha256 `d799b024…6d83b`): the released model, 650 prompts. Expert weights fitted on
  54 items of its own grading. Called c100.
- `stage1-step725000/jpp_conv625/olmo7b50pct_jpp_n625.pt` (sha256 `af4e8b55…12fa`): the 50% checkpoint, 625 prompts. Expert
  weights fitted on 48 items of its own grading. Called c50.

## The two runs

- **Experiment 9, c100 → the 50% checkpoint**: experiment 6 with c100 as the source and c50 as the target. Its items, practice and
  validation split, and held-out split are experiment 6's (the 50% n64 fit's grading, 198 held-out items).
- **Experiment 10, c50 → the released model**: experiment 8 with c50 as the source and c100 as the target. Its items and splits are
  experiment 8's (the 100% n64 fit's grading, 220 held-out items).

Each run uses its own copy of the earlier prompt (`task_prompt.txt` or `task_prompt8.txt`), changed only in the prompt count (650
or 625, "until it converged", in place of 64). Each copy is `task_prompt9.txt` or `task_prompt10.txt`.

## What is reused

- The GPU-recorded residuals of experiments 7 (50% model) and 8 (released model), with their splits and practice files. They
  depend on the model and the items, not on the lens, so no new recording is needed.
- The CPU scorer's check against the GPU harness is on the logit lens only. Each earlier check file holds its own source lens's
  ranks, and those lenses differ from the ones here.

## Budget and pods

Everything else is as in RULE6.md: the writer (`openai/gpt-6-astra`, reasoning "max"), 25 forward passes, 80 Python runs and 120
turns. Writer calls stop at $9 per run, since the key has $20.99 left for both. The two runs go in parallel, each on its own CPU pod
in EU-NL-1, with no volume. The final scoring is one L40S run on the EU-NL-1 volume after both patches are frozen.

## Scoring and verdicts (thresholds of the earlier experiments)

Each patch is scored on its held-out split together with its source and its target, all in the same run with the logit lens.
Filtered macro recall@10, paired bootstrap (2000 resamples, seed 0):
1. **The writer's edit helps**: patch minus source is at least 2.0 points and its 95% interval lies above 0. Harms if it lies below 0.
2. **It matches the fitted target**: within 2.0 points of the target, re-scored in the same run, or above it.

Reported without a verdict: probe-swap; the patch against the n64-based patches of experiments 6 and 8; and the same comparisons
without the held-out items in the source's or the target's fitting split. Those splits come from the converged runs' own gradings,
which may differ from the n64 fits', so some held-out items here may be in them; the stamps' `fitting_item_names` list them.
