# Experiment 11: the writer recipe from the converged 50% J-lens to Neuronpedia's released-model J-lens

Written 1 Dec 2026, before the run. Experiments 9 and 10 (RULE9.md) are on hold at the user's request. Their code is committed, but
they have not run.

## Question

Can a lens for the released model be written from the converged 50% J-lens, so that it reads that model as well as Neuronpedia's
J-lens, which was fitted on it?
- **Source**: `debanshd/olmo-3-7b-jpp-lenses@29c0684`, `stage1-step725000/jlens_conv950/olmo7b50pct_jlens_n950.pt` (sha256
  `cd232f78…a4abf3`). A plain J-lens of the 50% checkpoint: the mean Jacobian through the standard backward pass, 950 WikiText
  prompts, converged, no experts, no weights fitted on readout items. Called jl50.
- **Target**: Neuronpedia's J-lens of the released model (568 prompts, converged; experiment 7's npV0, converted unchanged).
  Neither lens has seen a readout item, so neither has a fitting split to flag.

## Method

Experiment 8's run, changed only in the lens:
- The released model's items and splits (the 100% n64 fit's grading), with experiment 8's GPU-recorded residuals reused.
- Experiment 8's prompt, with the lens paragraph describing this J-lens (`task_prompt11.txt`).
- The CPU-pod writer and the L40S final scoring on the EU-NL-1 volume.
- The writer and budget of RULE6.md. Writer calls stop at $25; the OpenRouter key now has no limit, and the account has about $79
  left.

## Verdicts (thresholds of the earlier experiments)

On the released model's 220 held-out items, the patch, jl50, Neuronpedia's J-lens and the logit lens are scored in the same run.
Filtered macro recall@10, paired bootstrap (2000 resamples, seed 0):
1. **The writer's edit helps**: patch minus jl50 is at least 2.0 points and its 95% interval lies above 0. Harms if it lies below 0.
2. **It matches the fitted target**: within 2.0 points of Neuronpedia's J-lens, or above it.

Reported without a verdict: probe-swap; the patch against the released model's J++ lenses (n64, from experiment 8's comparisons)
and experiment 8's patch; and the writer's own account of how much of the gain comes from the weights alone and how much from
fitting to practice labels.
