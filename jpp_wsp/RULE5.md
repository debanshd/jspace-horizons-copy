# Experiment 5: experiments 1 and 2 repeated on jeeva2812's J-lens

Written 30 Nov 2026, before the edit is computed and before anything is scored.

## Question

The same question as experiments 1 and 2, with jeeva2812's 100% J-lens as the source in place of the 100% J++ lens: can a lens for
the 50% checkpoint be written from it using only the two checkpoints' weights, with no prompts, no forward or backward passes and no
fitting?

## Known when this was written

The scores of experiments 1 to 4 (`RESULTS.md`), in particular that the output-side map alone (V2) read best in experiment 1, and
that jeeva's lens reads 42.5 filtered recall@10 on the 100% model. To keep this a repeat and not a pick of the past winner, the
primaries are again the full edits: least squares (as V1) and rotation (as P1).

## Source and inputs

- `jeeva2812/olmo3-jlens-checkpoints@a661f25`, `Jall_main.pt` (sha256 `582d71ee…f2cd2f85b`): 16 matrices J100_l, layers 0 to 30 in
  steps of 2, mapping into the residual after block 30 (its layer-30 matrix is the identity). Widened exactly to float32.
- The weights of `allenai/Olmo-3-1025-7B` at `a81bae4` (100%) and `6bfdeb0` (50%). Nothing else.

## The edits

J50_l = A J100_l B_l with experiments 1 and 2's estimators, code unchanged: `edit_lens.input_map` and `output_map` (ridge least
squares), `edit_lens2.input_rotation` and `output_rotation` (orthogonal Procrustes).
- B_l from block l+1's reading matrices, for every source layer. For layer 30 that is block 31.
- A from lm_head diag(final norm gain). The harness reads this lens's output with the unembedding, as it reads every lens, so the
  readout-side map is the one that keeps that readout consistent.
- A second output map, as an extra variant, because this lens maps into the residual after block 30 and not the last block: A31
  solves the least-squares problem with block 31's reading matrices and lm_head diag(g) stacked, each scaled by its 100% Frobenius
  norm as in experiment 1.

| name | lens | role |
|---|---|---|
| `jvL1` | A J B_l, least squares | **primary 1** (as V1) |
| `jvR1` | A J B_l, rotations | **primary 2** (as P1) |
| `jvL0` | J unedited | control (as V0) |
| `jvL2`, `jvR2` | A J, output side only | ablation |
| `jvL3`, `jvR3` | J B_l, input side only | ablation |
| `jvL4` | A31 J B_l | variant: output map from block 31 and the head |
| `jvL5` | A31 J | variant: that map, output side only |

## Scoring

The J++ post's readout and probe-swap evals on the 50% model, on its `held-out:0` split from the 50% fit's own correctness file
(`inputs/`): the same 198 items as experiments 1 and 2. On an RTX A6000, calling `run_cli.py` directly, as in experiment 3. Scored:
the nine lenses above and the logit lens. The 50% fit's own lens and experiments 1 and 2's lenses are not re-scored. They are
compared through their per-item ranks in `out/olmo-3-7b-50pct/`. The logit lens, in both runs, checks that the GPUs rank alike.

## Verdicts, thresholds those of experiments 1 and 2

Filtered macro recall@10, paired bootstrap over items within each task, 2000 resamples, seed 0. For each primary, jvL1 and jvR1:
1. **The edit helps**: primary minus jvL0 is at least 2.0 points and its 95% interval lies above 0. Harms if the interval lies below 0.
2. **The edit matches the fitted lens**: the primary is within 2.0 points of the fitted 50% J++ lens (39.5), or above it.

Reported without a verdict: the ablations and variants, probe-swap, full-vocabulary recall, the jeeva lenses against V1, V2 and P1,
and the share of the weight change the maps explain.
