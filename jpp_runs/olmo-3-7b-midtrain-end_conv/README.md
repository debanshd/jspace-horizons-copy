# OLMo 3 7B at the end of mid-training: J++ lens and plain J-lens fitted to convergence, scored on the same items

- **Code:** PR 18 (PR B) at `6ce65bb`, runs 3 and 4 of `jpp_evals/RUN_OLMO_JLENS.md`:
  `FIT=1 jpp_evals/run_pod.sh olmo-3-7b-midtrain-end` (J++) and then `FIT=1 LENS=j PRUNE=0 jpp_evals/run_pod.sh
  olmo-3-7b-midtrain-end` (J-lens), in one work folder, in `safety-research/jpp_lens` at `d7efc0d`, OMP/MKL threads at the
  pod's CPU quota, one RTX PRO 6000 Blackwell (RunPod CA-MTL-3), 2 Dec 2026 UTC (J++ from 03:14, J-lens from 09:58).
- **Model:** `allenai/Olmo-3-1025-7B` at `c3c800d` (`stage2-step47684`, the end of mid-training).
- **J++ lens** (`jpp/`): Jacobian Filtering with the LRP backward pass, 25-prompt blocks until Neuronpedia's rule stopped them at
  625 prompts (0.00183 per prompt), then the expert weights on the `fit:0` split.
- **J-lens** (`jlens/`): the standard backward pass (`lrp_mode none`) pooled into one average Jacobian per layer, no expert
  weights. It fell under the rule only at the last block (0.00186 per prompt at 1000 prompts), which is also the cap.
- **Same items:** the J-lens run reused the J++ run's correctness grading and router (identical `correctness.csv`), so all three
  lenses are scored on the same 215 held-out items (association 77, typo 77, multilingual 28, poetry 19, multihop 14), none of
  them in the J++ lens's fitting split. The logit-lens row is identical in both runs.

| lens | recall@10, filtered (%) | recall@1, filtered (%) | recall@10, whole vocabulary (%) | probe-swap top-1 | probe-swap top-5 (%) |
|---|---|---|---|---|---|
| logit lens | 27.6 | 11.8 | 27.3 | 7/38 | 50.0 |
| J-lens, 1000 prompts | 34.6 | 11.7 | 30.0 | 21/38 | 75.0 |
| J++ lens, 625 prompts | 43.5 | 22.4 | 42.3 | 21/38 | 71.4 |

As for OLMo 3 7B Think, the J++ lens's readout gain comes mostly from the typo task (recall@10 92.2% against 55.8% for the
J-lens and 36.4% for the logit lens); association and poetry stay near zero for all three lenses. On probe-swap the two fitted
lenses tie at 21/38 top-1 (J-lens at scale 2, J++ at scale 1), against 7/38 for the logit lens.

- `olmo7bmidend_jpp_n625.pt` sha256 `15e0fcbedf0ccf15f4d0147561026aed3b542b2122c554c4e67e96185f65ed6b`
- `olmo7bmidend_jlens_n1000.pt` sha256 `a916afda519234027583a2fecb79797a09e1415064ffe1d55433c33b5cbf0eb4`

The lenses and every rank, trial and log are in the private Hugging Face repo `debanshd/jspace-omni-jpp-runs` under
`olmo-3-7b_midtrain_end_conv/jpp/` (commit `16d6de1`) and `olmo-3-7b_midtrain_end_conv/jlens/` (commit `7cf4aa9`).
