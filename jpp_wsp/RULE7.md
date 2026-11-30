# Experiment 7: experiment 6's writer recipe, on Neuronpedia's OLMo 3 7B J-lens

Written 30 Nov 2026, before the run.

## What changes from experiment 6

- **Source lens**: Neuronpedia's J-lens of the released model, `neuronpedia/jacobian-lens@e166deb`,
  `olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt` (sha256 `0683d972…57073183`). It is a plain
  J-lens: the mean Jacobian of the final residual with respect to each layer's residual over WikiText prompts, converged at 568
  prompts, with no experts and no fitted weights. `convert_np.py` rewrites it in the harness's lens format, as float32, with the
  matrices unchanged. Called npV0.
- **The writer's prompt**: experiment 6's, with only the paragraph describing the lens changed to this one (`task_prompt7.txt`).
- **Pods, after the user's standing instruction** (README): one RunPod network volume holds everything (see the amendment). A GPU pod
  records the 50% model's residuals once and checks the scorer against the harness. A CPU-only pod runs the writer's kernel and
  scores its practice and validation passes on CPU from those residuals. A GPU pod does the final scoring.
- **Spending** stops at $30 of writer calls (the OpenRouter key's limit leaves about $37).

Everything else is as in RULE6.md, unchanged: the writer (`openai/gpt-6-astra`, reasoning "max"), the budget (25 forward passes,
80 Python runs, 120 turns), the kernel API and its rules, the pass types, the practice and validation items (the same split, seed
0), the held-out items and the bootstrap.

## The CPU scorer

CPU arithmetic can shift a few ranks against the GPU harness. The CPU forward server is checked against the harness's GPU ranks on
the held-out items for npV0 and the logit lens. It reports the share of ranks that differ, and runs anyway. The writer's passes are
for its own use. Every number in the verdicts comes from the final GPU scoring.

## Verdicts (thresholds of experiments 1, 2 and 6)

On the 198 held-out items, filtered macro recall@10, paired bootstrap (2000 resamples, seed 0), scored on GPU beside npV0 and the
logit lens:
1. **The writer's edit helps**: patch minus npV0 is at least 2.0 points and its 95% interval lies above 0. Harms if the interval
   lies below 0.
2. **It matches the fitted 50% J++ lens**: within 2.0 points of 39.5, or above it.

Reported without a verdict: probe-swap; the patch against experiment 6's patch (53.8) and V2; and how much of the gain is weight-only
and how much comes from fitting to practice labels, per the writer's own account. If the converged 50% J-lens being fitted elsewhere
(`jspace-olmo7b50-jlens-conv`) is published before this run is scored, it is also scored beside the patch, as the plain-J-lens
target, without a verdict.

## Amendment, 30 Nov, before any score of the writer's edits

The volume moved to EU-NL-1 (`9i7y3gnyb7`). The first, in CA-MTL-1, was deleted: that data center had no CPU pods free, and EU-SE-1
offers no volumes. The GPU is therefore an L40S, not an A40, for both the recording and the final scoring. The recording on the A40
gave npV0 30.04 and the logit lens 28.38 filtered recall@10 on the held-out items, with 0 of 3,290 ranks differing from the
harness, and it is redone on the L40S. Nothing else changes.

## Amendment 2, 30 Nov, before any score of the writer's edits

No CPU pod could mount the volume in EU-NL-1 at any size, though CPU pods without one were free. The CPU pod therefore has no volume:
it gets its own copy of the harness, the checkpoints and the converted lens, and the GPU-recorded residuals, splits and practice
file are copied to it from the volume (`cpu_setup7.sh`). The writer's patch goes back to the volume for the final scoring on the
L40S. The L40S recording gave npV0 30.30 and the logit lens 28.12 on the held-out items, with 0 of 3,290 ranks differing from the
harness.

## Amendment 3, 30 Nov, before any score of the writer's edits

The patch rebuilt on the GPU pod has sha256 `c1ffc5f4…994ffd8`, not the frozen `8d0050c0…6b0823`. The only difference is the
`creation_time` the harness writes into a lens file's config: npV0 was converted separately on the CPU pod and on the GPU pod.
On the GPU pod it was checked (`check_content.py`) that npV0's matrices equal the pinned Neuronpedia source widened to float32, and
that the patch's matrices equal that source with the seven frozen edits (each matching `edits_sha256` in `frozen7.json`). The
matrices' content sha256 is `4ae6b1a6…7fef4f1d`. The scoring proceeds on the rebuilt file, its byte hash recorded in place of the
frozen one.
