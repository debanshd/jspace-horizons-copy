# Experiment 6: weight-space programming with a writer model, after the dspy-wsp recipe

Written 30 Nov 2026, before the run. The question of experiments 1 and 2, asked the way the Cmpnd post
(cmpnd.ai/blog/weight-space-programming-dspy, 13 Nov 2026) and its optimizer `dspy-wsp` 0.2.0 do it: a frontier writer model reads
and edits weights directly in a sandboxed kernel, with a fixed budget of forward passes on practice examples, and its best edit
becomes the patch. `dspy-wsp` cannot edit a lens (it edits a served model's own weights and refuses the output layer), so this is
its loop rebuilt around the lens, with its writer prompt adapted (`dspy_wsp/prompts.py`, decision-model variant, MIT; itself from
Takehi et al.'s Experiment 8 prompt, CC BY 4.0).

## The object

- **Start**: V0, the 100% J++ lens as is (`olmo7b_jpp_n64.pt`, 31 matrices of 4096 x 4096, source layers 0 to 30).
- **Goal**: a lens for the 50% checkpoint (`stage1-step725000`) that scores higher on the J++ post's readout eval on the 50% model.
- **Editable**: the lens matrices only. The writer can read, not change, both checkpoints' weights.

## The writer and its budget (fixed now)

- `openai/gpt-6-astra` through OpenRouter, `reasoning.effort = "max"`: the post's writer and setting.
- At most 25 forward passes (the post's `max_passes`), 80 Python runs (dspy-wsp's default is 300; fewer, for cost), 900 s per run,
  output cut at 6,000 characters (default 10,000), at most 120 writer turns.
- Spending stops at $40 of writer calls, as counted by OpenRouter's reported cost. The key's own limit is $50.

## Kernel and passes (on one RTX A6000 pod, no credentials on it)

- Python kernel (CPU PyTorch, numpy) with `NAMES`, `SHAPES`, `load`, `load_original`, `save_edit`, `drop_edit`, `edited` and `tok`
  as in `dspy-wsp`. Lens tensors are `lens.J.<layer>`; the checkpoints' tensors, read-only, are `m100.<name>` and `m50.<name>`.
  `save_edit` takes lens tensors only and refuses an edit that only multiplies a whole tensor by a constant.
- Forward passes, each counting one whatever its size:
  - READOUT: the J++ readout eval (Readout Filtering on, layers 4 to 28) on chosen practice items with the original lens, the
    edited lens or both. It returns recall@1 and @10, the paired difference with its standard error, and per-item ranks to the work
    folder.
  - READ: the 50% model's residuals at each practice item's readout position, at the seven read layers, with each item's candidate
    token ids.
  - VALIDATION: both lenses on the validation set, aggregate scores only.
- Closed-form edits are allowed, as in `dspy-wsp`'s decision-model rules (`simulate_head`): the writer may recompute a lens's
  readout from READ residuals and the 50% unembedding, and derive edits from them, for example by least squares. It may not run the
  model in the kernel, use gradients or iterative fitting, or search the internet.

## Data

- **Practice and validation**: the 50% model's `fit:0` items (those its fitted J++ lens's expert weights saw), plus the 245 items it
  answers wrongly (experiment 4). 25% of these, stratified by task and correctness, go to validation (the post's `holdout=0.25`),
  seed 0.
- **Final evaluation**: the `held-out:0` split, the same 198 items as experiments 1 and 2. They are disjoint from practice and
  validation (checked on the pod), and the writer is never shown them.
- The fitted 50% lens is never on the pod.

## The result and verdicts (thresholds of experiments 1 and 2)

- The patch is the edit left in the work folder at the end, as in `dspy-wsp`. If none is left, the patch is V0.
- It is scored once on the held-out items, with readout (filtered and full) and probe-swap, beside V0 and the logit lens. It is
  compared with the fitted 50% lens and experiments 1 and 2 through their per-item ranks in `out/`, with the logit lens as the check
  across runs.
- Paired bootstrap of filtered macro recall@10, 2000 resamples, seed 0:
  1. **The writer's edit helps**: patch minus V0 is at least 2.0 points and its 95% interval lies above 0. Harms if the interval
     lies below 0.
  2. **It matches the fitted lens**: within 2.0 points of 39.5, or above it.
- Reported without a verdict: patch against V1 (46.2) and V2 (49.1), the writer's own practice and validation gains, its cost,
  and its full transcript (`out6/transcript.jsonl`).
