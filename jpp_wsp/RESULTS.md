# Results: experiments 1 and 2, scored together (26 Nov 2026, one H200, `out/`)

Setup check: the fitted 50% lens re-scored at 39.5 filtered recall@10, the number of the original run, on the same 198 held-out
items (multihop 12, multilingual 13, typo 77, association 77, poetry 19).

| lens | filtered r@10 | filtered r@1 | full r@10 | probe-swap top-1 |
|---|---|---|---|---|
| logit | 28.1 | 8.9 | 28.1 | 9.8 |
| target: fitted 50% J++ | 39.5 | 21.2 | 38.9 | 48.8 |
| V0: 100% lens unedited | 36.1 | 17.2 | 34.7 | 51.2 |
| **V1: least-squares transport (exp 1 primary)** | **46.2** | 26.6 | 43.5 | 39.0 |
| V2: output side only | 49.1 | 22.5 | 47.0 | 43.9 |
| V3: input side only | 35.5 | 17.4 | 34.7 | 48.8 |
| **P1: rotation transport (exp 2 primary)** | **40.8** | 24.4 | 39.8 | 39.0 |
| P2: output rotation only | 42.3 | 21.5 | 40.6 | 46.3 |
| P3: input rotation only | 34.7 | 17.3 | 34.2 | 48.8 |

Paired bootstrap of filtered r@10 (points, 95% interval), `verdicts1.json` and `verdicts2.json`:

- Experiment 1: V1 - V0 = +10.1 [4.9, 15.7]: **the edit helps**. V1 - target = +6.7 [1.4, 12.6]: **matches the fitted lens** (above it).
- Experiment 2: P1 - V0 = +4.7 [0.7, 9.3]: **the edit helps**. P1 - target = +1.3 [-3.6, 6.4]: **matches the fitted lens**.
- V0 - target = -3.4 [-7.3, 0.4]: the 100% lens unedited does not transfer (just over the 2-point margin).
- Without a verdict: P1 - V1 = -5.4 [-11.5, 0.5], so the rotation did not beat least squares. The output side carries the gain in both
  experiments (V2 49.1, P2 42.3), and the input side alone does nothing (V3, P3 at V0's level). On the held-out items the 100% lens's
  expert weights never saw, the order is the same (V2 49.5, V1 43.9, P1 39.7, target 39.2, V0 35.5).

What this does not show:
- The causal eval goes the other way: on probe-swap the edits are below the target and V0 (V1 and P1 39.0% against 48.8% and 51.2%,
  41 trials).
- Cosine with the target (`cosine.json`) did not predict the readout: V1 is further from the target than V0 by cosine and scores
  10 points higher.
- Multihop, multilingual and poetry have 12 to 19 items each, so their per-task numbers move a lot with a few items. Most of the gain
  comes from typo and association.

# Experiment 3: jeeva2812's OLMo 3 7B J-lens (27 Nov 2026, one RTX A6000, `out3/`)

On the 100% model's held-out split (220 items), beside the earlier run's scores on the same split. The logit lens agrees with the
earlier run on 219 of 220 items (32.8 against 33.0), so the two runs are comparable.

| lens | filtered r@10 | filtered r@1 | full r@10 | probe-swap top-1 |
|---|---|---|---|---|
| logit | 32.8 | 12.4 | 32.8 | 16.3 |
| Neuronpedia J-lens (earlier run) | 37.6 | 13.9 | 33.0 | 39.5 |
| **jeeva `Jall_main` J-lens** | **42.5** | 16.2 | 41.0 | 44.2 (19/43) |
| 100% J++ lens (earlier run) | 53.4 | 27.4 | 45.9 | 53.5 |

`verdicts3.json`: jeeva - Neuronpedia = +4.9 points [1.8, 8.1], so **as good as Neuronpedia's J-lens**, in fact above it. jeeva - J++
= -10.9 [-16.3, -5.9]. jeeva maps into block 30 rather than the last block, and its prompt count is unknown.

# Experiment 4: the lenses' readouts on the 50% model's failures (29 Nov 2026, one RTX A6000, `out4/`)

The 245 readout items the 50% checkpoint answers wrongly in its recorded grading (multihop 79, multilingual 91, poetry 75), all
scoreable, read on the 50% model. Beside each item is the 100% model's recorded correctness on the same item and prompt: it gets 43
of them right (multihop 10, multilingual 22, poetry 11). Per item and lens, in `out4/olmo-3-7b-50pct/failures_by_item.csv`: the best
rank of the intermediate, its layer, hit@1 and hit@10, the 100% correctness, and a flag for the 9 items in the 100% lens's fitting
split. `failures_summary.csv` has every group in both modes.

Filtered recall@10 (% of items whose intermediate reaches the top 10 at some read layer):

| lens | all 245 | multihop | multilingual | poetry | 100% wrong too (202) | 100% right (43) |
|---|---|---|---|---|---|---|
| logit | 23.9 | 36.7 | 30.4 | 2.7 | 22.6 | 30.4 |
| native 50% J++ | 25.4 | 44.3 | 22.3 | 9.3 | 24.8 | 28.3 |
| V0: 100% lens as is | 24.5 | 43.0 | 25.2 | 4.0 | 22.6 | 33.3 |
| V1: least squares | 27.0 | 48.5 | 27.2 | 4.0 | 25.5 | 33.7 |
| V2: output side only | 28.6 | 44.3 | 32.0 | 8.0 | 27.0 | 36.2 |
| V3: input side only | 21.4 | 39.2 | 22.5 | 1.3 | 20.2 | 27.3 |
| P1: rotation | 26.3 | 44.3 | 30.0 | 2.7 | 24.1 | 36.2 |
| P2: output rotation only | 26.0 | 41.8 | 29.4 | 5.3 | 24.6 | 32.8 |
| P3: input rotation only | 23.0 | 39.2 | 24.6 | 4.0 | 21.6 | 29.7 |

Reading it, without verdicts (RULE4.md set none):
- Even where the 50% model answers wrongly, every lens finds the intermediate in the top 10 on about a quarter of the items. This
  holds most on multihop (37 to 49%) and hardly on poetry (1 to 9%).
- Every lens reads the intermediate more often on the 43 items the 100% model gets right than on the 202 it also fails, by 3.5 to
  12 points. The 43 are few, so these differences are rough.
- The transported lenses keep the order they had on the 50% model's correct items: V2 and V1 above the native lens, V3 and P3 below.

# Experiment 5: experiments 1 and 2 repeated on jeeva2812's J-lens (30 Nov 2026, one RTX A6000, `out5/`)

The 50% model's 198 held-out items, the same as experiments 1 and 2. Their lenses come from that earlier run's per-item ranks. The
logit lens agrees with the earlier run on 197 of 198 items (28.4 against 28.1).

| lens | filtered r@10 | full r@10 |
|---|---|---|
| logit | 28.4 | 28.4 |
| fitted 50% J++ (earlier run) | 39.5 | 38.9 |
| jvL0: jeeva's 100% lens unedited | 36.4 | 35.9 |
| **jvL1: least squares** | **38.7** | 38.1 |
| jvL2: output side only | 40.0 | 39.0 |
| jvL3: input side only | 38.1 | 38.1 |
| jvL4: output map from block 31 and the head | 34.4 | 34.4 |
| jvL5: that map, output side only | 35.8 | 35.3 |
| **jvR1: rotations** | **37.5** | 36.9 |
| jvR2: output rotation only | 38.2 | 38.0 |
| jvR3: input rotation only | 37.1 | 36.4 |
| for reference, from the J++ source: V0 / V1 / V2 / P1 | 36.1 / 46.2 / 49.1 / 40.8 | |

`verdicts5.json`:
- jvL1 - jvL0 = +2.2 [-2.2, 7.0]: **the edit does not help** (the interval includes 0). jvL1 - fitted lens = -0.9 [-4.8, 3.3]:
  **matches the fitted lens**.
- jvR1 - jvL0 = +1.0 [-2.7, 5.8]: **does not help**. jvR1 - fitted lens = -2.1: **does not match** (just past the 2-point margin).
- Without a verdict:
  - Unedited, jeeva's lens already transfers about as well as the J++ lens does (36.4 against 36.1).
  - The edits add far less to it (+1 to +4 points) than to the J++ lens (+5 to +13).
  - The block-31 output map, the variant added for this lens, hurts (34.4).
  - Probe-swap top-1 is 30 to 40% for every jeeva lens. This run counts 43 trials against 41 in experiments 1 and 2, so its swap
    numbers are not comparable across the two runs.

# Experiment 6: a writer model edits the J++ lens, after the dspy-wsp recipe (30 Nov 2026, one RTX A6000, `out6/`)

The writer, `openai/gpt-6-astra` with reasoning at "max" through OpenRouter, worked in the pod's kernel for 74 turns: 25 forward
passes, 48 Python runs, $12.53 of writer calls, plus about $1.60 of pod time. The forward-pass server reproduced the harness exactly
(0 of 3,290 ranks differ). Its patch edits the seven read layers only, and was frozen (`frozen6.json`) before this one scoring on
the 198 held-out items, which the writer never saw. V0 scores identically in this run and the earlier one (all 198 items agree).

| lens | filtered r@10 | filtered r@1 | full r@10 | probe-swap top-1 (this run) |
|---|---|---|---|---|
| logit | 28.4 | 8.9 | 28.4 | 9.3 |
| V0: the 100% lens as is | 36.1 | 17.2 | 34.7 | 51.2 (22/43) |
| fitted 50% J++ (earlier run) | 39.5 | 21.2 | 38.9 | |
| V1 / V2 (experiment 1, earlier run) | 46.2 / 49.1 | 26.6 / 22.5 | 43.5 / 47.0 | |
| **wspW: the writer's patch** | **53.8** | **29.0** | **52.4** | **53.5 (23/43)** |

`verdicts6.json`:
- patch − V0 = +17.7 [10.3, 25.5]: **the writer's edit helps**.
- patch − fitted 50% lens = +14.3 [6.5, 22.5]: **matches the fitted lens**, and in fact scores above it.
- Without a verdict: patch − V2 = +4.7 [−2.6, 12.3] and patch − V1 = +7.6 [−0.3, 15.7]. Probe-swap does not drop: 23 of 43,
  against 22 for V0. In experiments 1 and 2 the edits lost steering.

What the patch is, per the writer's summary (`out6/transcript.jsonl`, `writer_notes.md`):
- A partial output-head transport derived from the weights (the idea of experiment 1's A). On its own it gained only +1.0 ± 2.1 on
  validation.
- A low-rank "semantic" correction, fitted in closed form (task-balanced ridge regression) from the practice residuals to their
  intermediate words. This carries nearly all of the gain.
- A small embedding-based correction at layers 20 to 28.

So most of the improvement comes from fitting the readout to the eval's own kind of labels on the 50% model (practice: 32.6 → 97.5,
fitted), within the rule's closed-form allowance. It is closer to training a probe for these five tasks than to transporting the
lens. Two further points to keep in mind:
- The writer chose among its candidates on the validation set (eight validation passes). Its validation gain (+27.7) is therefore
  optimistic, and the held-out +17.7 is the honest figure.
- Typo and association items are not graded, so the practice file labels them `model_answers_correctly: true`.

# Experiment 7: the writer recipe on Neuronpedia's OLMo 3 7B J-lens (30 Nov 2026, CPU pod for the writer, L40S for evals, `out7/`)

The writer worked for 73 turns (25 forward passes, 47 Python runs) on a CPU-only pod, at $7.65 of writer calls. The GPU steps ran on
an L40S with the network volume: the one-time recording of residuals (0 of 3,290 ranks differ from the harness), and the final
scoring. Pods cost about $2.40 in all, of which about $1.60 was the CPU pod. The CPU scorer moved 126 of 3,290 ranks but none of
the recall figures. The patch edits the seven read layers; its rebuilt file matches the frozen edits exactly (amendment 3). On the
198 held-out items the logit lens agrees with the earlier H200 run on every item.

| lens | filtered r@10 | filtered r@1 | full r@10 | probe-swap top-1 (this run) |
|---|---|---|---|---|
| logit | 28.1 | 8.9 | 28.1 | 9.1 (4/44) |
| npV0: Neuronpedia's 100% J-lens as is | 30.3 | 10.3 | 29.4 | 40.9 (18/44) |
| fitted 50% J++ (earlier run) | 39.5 | 21.2 | 38.9 | |
| V0: the 100% J++ lens as is (earlier run) | 36.1 | 17.2 | 34.7 | |
| **npW: the writer's patch** | **45.7** | 20.9 | 42.7 | 40.9 (18/44) |
| for reference: experiment 6's patch of the J++ lens | 53.8 | 29.0 | 52.4 | |

`verdicts7.json`:
- npW − npV0 = +15.4 [9.8, 21.3]: **the writer's edit helps**.
- npW − fitted 50% J++ lens = +6.2 [−0.5, 13.2]: **matches the fitted lens**, and the point estimate is above it.
- Without a verdict: npW − V2 = −3.4 [−10.9, 4.0] and npW − V1 = −0.5. Probe-swap is unchanged, 18 of 44 in both.

The edit is made the same way as experiment 6's, per the writer's summary (`out7/transcript.jsonl`, `writer_notes.md`):
- A partial output-head map derived from the weights. It gained +2.4 ± 1.0 on validation.
- A low-rank correction fitted in closed form on the practice items' labels, which carries most of the gain.
- Different early layers weighted toward different intermediates.

So, as in experiment 6, most of the gain is fitting the readout to the eval's labels on the 50% model, not transporting the lens.
Starting from the plain J-lens, the patch ends 8 points below experiment 6's, which started from the J++ lens.

# Experiment 8: the writer recipe in reverse, from the 50% J++ lens to the released model (30 Nov 2026, CPU writer, L40S evals, `out8/`)

The writer worked for 75 turns (25 forward passes, 49 Python runs) on a CPU-only pod, at $8.82 of writer calls. Pods cost about
$2.20 in all. The L40S recording reproduced the harness exactly (0 of 4,228 ranks differ). The rebuilt patch matched its frozen
sha256 byte for byte. The scoring used the released model's 220 held-out items, and the logit lens agrees with the 100% fit's run on
every item.

| lens, on the released model | filtered r@10 | filtered r@1 | full r@10 | probe-swap top-1 (this run) |
|---|---|---|---|---|
| logit | 33.0 | 12.4 | 32.8 | 16.3 (7/43) |
| Neuronpedia J-lens (100% fit's run) | 37.6 | 13.9 | 33.0 | 39.5 (that run) |
| jeeva J-lens (experiment 3) | 42.5 | 16.2 | 41.0 | 44.2 (that run) |
| j50V0: the 50% J++ lens as is | 42.4 | 21.8 | 41.0 | 46.5 (20/43) |
| fitted 100% J++ lens, the target (100% fit's run) | 53.4 | 27.4 | 45.9 | 53.5 (that run) |
| **j50W: the writer's patch** | **61.2** | **38.3** | **61.2** | **51.2 (22/43)** |

`verdicts8.json`:
- j50W − j50V0 = +18.8 [13.7, 24.2]: **the writer's edit helps**.
- j50W − fitted 100% J++ lens = +7.8 [1.5, 13.8]: **matches the fitted lens**, and is above it with the interval clear of 0.
- The same holds on the 202 held-out items that the 50% lens's expert weights never saw: +18.8 and +6.7 [0.1, 12.6].
- Without a verdict: j50W is 23.7 points above Neuronpedia's J-lens and 18.7 above jeeva's, and probe-swap rises slightly
  (22/43 against 20/43).

The writer's account (`out8/transcript.jsonl`, `writer_notes.md`):
- An output rotation derived from the weights, aligning the two checkpoints' effective unembeddings. In this direction it helped on
  its own: validation 37.5 → 42.3.
- Closed-form ridge corrections of rank at most 202, fitted on the practice items' labels, at layers 8 to 24.
- A lexical decoder at layer 4, derived from the weights.
- Rotation only at layer 28.

As in experiments 6 and 7, the large gain comes from fitting to the eval's labels on the target model. The patch outscores the lens
fitted on that model because it is tuned to these five tasks, not because it is a better lens in general.

# Experiment 11: the writer recipe from the converged 50% J-lens to the released model (1 Dec 2026, CPU writer, L40S evals, `out11/`)

The writer worked for 73 turns (25 forward passes, 47 Python runs), at $9.74 of writer calls plus about $2 of pods. It had both
checkpoints' weights and the 50% J-lens, never the target. An audit of its 110 kB of code found no internet access, no target lens
and no gradients. The rebuilt patch matched its frozen sha256. On the released model's 220 held-out items, the logit lens agrees with
the 100% fit's run and with experiment 8's run on every item.

| lens, on the released model | filtered r@10 | filtered r@1 | full r@10 | probe-swap top-1 |
|---|---|---|---|---|
| logit | 33.0 | 12.4 | 32.8 | 7/43 |
| jl50: the 50% J-lens as is | 32.9 | 16.5 | 32.1 | 18/43 |
| Neuronpedia's J-lens, the target (this run, float32) | 36.6 | 13.6 | 33.1 | 17/43 |
| **jl50W: the writer's patch** | **42.6** | 19.9 | 41.3 | 15/43 |
| for reference: the n64 J++ lens / experiment 8's patch | 53.4 / 61.2 | 27.4 / 38.3 | | |

Neuronpedia's lens reads 36.6 here, against 37.6 in the 100% fit's run. The matrices are the same, but that run loaded them in float16.

`verdicts11.json`:
- jl50W − jl50 = +9.7 [7.0, 12.4]: **the writer's edit helps**.
- jl50W − Neuronpedia's J-lens = +6.0 [3.7, 8.5]: **matches the target**, and is above it with the interval clear of 0.
- Unedited, the 50% J-lens is 3.7 points below the target [−6.7, −0.6].
- Without a verdict: probe-swap drops slightly, from 18 to 15 of 43, and the patch stays far below the J++ lenses (−10.9 against
  n64).

Unlike experiments 6 to 8, the writer reports that no intermediate-word labels went into its final matrices. Its edit is:
- an output map between the two checkpoints' final FFN output weights, derived from the weights;
- a rank-one offset correction;
- a regularized correction to residual variation, calibrated on 100 practice residuals with no targets.

The gain therefore stays modest, +9.7 against +15 to +19 in the label-fitted runs. It is the closest of these runs to deriving the
100% lens from the 50% one through the weights.
