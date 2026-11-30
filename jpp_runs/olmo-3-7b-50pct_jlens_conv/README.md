# OLMo 3 7B at 50% of training: a plain J-lens fitted to convergence (950 prompts), scored beside the J++ lens

- **Code:** PR 18 (PR B) at `77a61cd`, `FIT=1 LENS=j PRUNE=0 jpp_evals/run_pod.sh olmo-3-7b-50pct`, in `safety-research/jpp_lens` at
  `d7efc0d`, OMP/MKL threads at the pod's CPU quota (13), one RTX PRO 6000 Blackwell (RunPod US-NC-3), 30 Nov 2026 UTC.
- **Model:** `allenai/Olmo-3-1025-7B` at `6bfdeb0` (`stage1-step725000`).
- **Fit:** the standard backward pass (`lrp_mode none`), 25-prompt blocks until Neuronpedia's rule stopped them at 950 prompts
  (0.0018 per prompt; `convergence.csv` in the archive), the sums pooled into one average Jacobian per layer, no expert weights.
- **Same items as the J++ lens:** the run reused the converged J++ run's correctness grading and router, and scored the published J++
  lens (`olmo7b50pct_jpp_n625.pt`, from `debanshd/olmo-3-7b-jpp-lenses`) in the same pass: 198 held-out items, none of them in the
  J++ lens's fitting split. The J++ row reproduces its published scores exactly.

| lens | recall@10 (%) | recall@1 (%) | probe-swap top-1 |
|---|---|---|---|
| logit lens | 27.9 | 8.9 | 4/43 |
| J-lens, 950 prompts (this) | 30.5 | 10.0 | 19/43 |
| J++ lens, 625 prompts | 39.7 | 21.3 | 18/43 |

- `olmo7b50pct_jlens_n950.pt` sha256 `cd232f78b0c88954ac4c6b313a53002c1243e3915302b73c91a78af3efa4abf3`
The lens and every rank, trial and log are in the private Hugging Face repo `debanshd/jspace-omni-jpp-runs` (commit `601474d`) under `olmo-3-7b-50pct_jlens_conv/`.
