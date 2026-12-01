# OLMo 3 7B Think: J++ lens and plain J-lens fitted to convergence, scored on the same items

- **Code:** PR 18 (PR B) at `96a75dd`, `FIT=1 jpp_evals/run_pod.sh olmo-3-7b-think` (J++) and then
  `FIT=1 LENS=j PRUNE=0 jpp_evals/run_pod.sh olmo-3-7b-think` (J-lens), in `safety-research/jpp_lens` at `d7efc0d`,
  OMP/MKL threads at the pod's CPU quota, 30 Nov to 1 Dec 2026 UTC.
- **Model:** `allenai/Olmo-3-7B-Think` at `d97e442`.
- **J++ lens** (`jpp/`): one H100 80GB (RunPod US-MO-1). Jacobian Filtering with the LRP backward pass, 25-prompt blocks until
  Neuronpedia's rule stopped them at 625 prompts (0.00175 per prompt), then the expert weights on the `fit:0` split.
- **J-lens** (`jlens/`): one RTX PRO 6000 Blackwell (RunPod CA-MTL-3). The standard backward pass (`lrp_mode none`) pooled into one
  average Jacobian per layer, no expert weights. It never met the rule (0.0034 per prompt at the end), so it stopped at the
  1000-prompt cap.
- **Same items:** the J-lens run reused the J++ run's correctness grading and router (identical `correctness.csv`), so both lenses
  are scored on the same 211 held-out items (association 77, typo 77, poetry 31, multihop 16, multilingual 10), none of them in the
  J++ lens's fitting split. The logit-lens row is the same except for whole-vocabulary recall@10 (28.0 vs 27.8).

| lens | recall@10, filtered (%) | recall@1, filtered (%) | recall@10, whole vocabulary (%) | probe-swap top-1 | probe-swap top-5 (%) |
|---|---|---|---|---|---|
| logit lens | 29.3 | 13.3 | 28.0 / 27.8 | 4/39 | 50.0 |
| J-lens, 1000 prompts | 32.4 | 12.2 | 29.4 | 11/39 | 53.1 |
| J++ lens, 625 prompts | 42.1 | 21.3 | 40.2 | 13/39 | 68.8 |

The J++ lens's gain comes mostly from the typo task (recall@10 89.6% against 57.1% for the J-lens and 36.4% for the logit lens);
association and poetry stay near zero for all three lenses.

- `olmo7bthink_jpp_n625.pt` sha256 `e817ec918aef539b497d32a3045b57e7d66522fb540678d8e763fdd1a2a68357`
- `olmo7bthink_jlens_n1000.pt` sha256 `5cefd5aeaa6569e08378482d144c9e9fb732223f325f27ca14447f986d8db5bd`

The lenses and every rank, trial and log are in the private Hugging Face repo `debanshd/jspace-omni-jpp-runs` under
`olmo-3-7b_think_conv/jpp/` (commit `6e74822`) and `olmo-3-7b_think_conv/jlens/` (commit `4abbf5d`).
