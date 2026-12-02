# Executor instructions: J++ lens and J-lens for OLMo 3 7B Think and the end of mid-training

**Goal.** Fit a J++ lens and a J-lens from scratch for each of two OLMo 3 7B models, score them with the J++ post's evals, and
upload the lenses and scores to Hugging Face.

| run | model (key) | revision | lens | command |
|---|---|---|---|---|
| 1 | `olmo-3-7b-think`: `allenai/Olmo-3-7B-Think` | `main` (`d97e442`) | J++ lens | `FIT=1` |
| 2 | `olmo-3-7b-think` | `main` (`d97e442`) | J-lens, in run 1's folder | `FIT=1 LENS=j` |
| 3 | `olmo-3-7b-midtrain-end`: `allenai/Olmo-3-1025-7B` | `stage2-step47684` (`c3c800d`) | J++ lens | `FIT=1` |
| 4 | `olmo-3-7b-midtrain-end` | `stage2-step47684` (`c3c800d`) | J-lens, in run 3's folder | `FIT=1 LENS=j` |

Each model's two runs share one work folder. The J-lens run then reuses the J++ run's correctness grading and router, and its
scoring step scores both lenses on the same held-out items. Do Think first (runs 1 and 2), then the end of mid-training.

**The model.** It is the final model of the Think post-training line (SFT, then DPO, then RL), built on the released OLMo 3 7B
base model. Its weights are about 24% from the base, nearly all from SFT; DPO and RL each move them by under 0.2%. So this one
model stands for the whole line. It keeps the base model's YaRN rope scaling.

**The end of mid-training.** `stage2-step47684` is the last step of mid-training (stage 2, 100B tokens), before the long-context
stage (50B tokens) that ends at the released model. Use exactly the branch `stage2-step47684`. The three branches whose names
start the same way and end in `-mix-...-from-2T-ckpt` are side experiments, not this checkpoint; the manifest pins the right
commit. It has no YaRN rope scaling, and the released model's weights are about 33% away from it.

**The code.** `jpp_evals/` on branch `pr-b-olmo-jpp` (PR B, #18), at the commit that limits these instructions to the Think model,
or later. It runs in the J++ post's harness. Every fit adds blocks of 25 prompts until Neuronpedia's convergence rule stops it:
at least 100 prompts, at most 1000.
- J++ lens: the LRP backward pass and the J++ expert weights.
- J-lens: the standard backward pass, pooled.

Do not change the prompts, the thresholds or the settings. If something forces a change, stop and report it.

## 1. The pod (RunPod)

- **GPU:** one with at least 80 GB: H100, H200 or RTX PRO 6000. The earlier OLMo 7B J++ fits ran on an RTX PRO 6000 at about
  870 s per block.
- **Image:** `runpod/pytorch:1.4.1-cu1281-torch280-ubuntu2404`. The harness needs a CUDA 12.8 driver.
- **RAM:** 128 GB or more. The convergence check holds about 50 GB of sums in CPU memory for this model.
- **Disk:** at least 750 GB on the volume that holds `WORK`.
  - Each 25-prompt block writes its own sums checkpoint: 31 layers × 8 experts × 4096² in fp32, about 16.6 GB. A fit that runs
    to 1000 prompts writes 40 of them.
  - Run one fit at a time. Before each J-lens run (2 and 4), free the J++ run's `artifacts/` once its upload is checked (step 6).
  - After the first block, check the real size with `du -sh $WORK/fits/*/artifacts`. If it is far from 16.6 GB, recompute the
    disk you need before going on.
- **Name:** `jspace-olmo7b-think-midtrain-lenses`, so its purpose is obvious in the pod list.
- **Cost:** about 5 to 7 hours per run, 20 to 28 hours for all four. Each model can also go to its own pod. Never leave a pod
  idle: see step 7.

## 2. Set up

```bash
git clone -b pr-b-olmo-jpp https://github.com/debanshd/jspace-horizons-copy.git /workspace/repo   # needs read access
cd /workspace/repo && git log --oneline -1                                                       # this commit or later
# Threads at the pod's CPU quota: the container sees the host's cores, and oversubscribing slows the CPU-side steps
Q=$(awk -v n="$(nproc)" '{ if ($1 == "max") print n; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max 2>/dev/null || nproc)
export OMP_NUM_THREADS=$Q MKL_NUM_THREADS=$Q
```

`run_pod.sh` installs `uv`, checks out the harness (`safety-research/jpp_lens` at `d7efc0d`) and builds its environment. Every
model and file it downloads is public, so the runs need no token. Only the upload in step 6 does.

## 3. Run, one at a time

Give each model a fresh folder: a folder holding other fits would get them re-scored with this run.

```bash
cd /workspace/repo
export PRUNE=0
mkdir -p /workspace/lenses
# run 1: the J++ lens
WORK=/workspace/lenses/olmo-3-7b-think FIT=1 nohup jpp_evals/run_pod.sh olmo-3-7b-think > /workspace/lenses/run1.log 2>&1 &
```

When run 1 has finished and its upload is checked (steps 5 and 6), free its sums and start run 2 in the same folder:

```bash
# run 2: the J-lens, in run 1's folder
WORK=/workspace/lenses/olmo-3-7b-think FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b-think > /workspace/lenses/run2.log 2>&1 &
```

Then the end of mid-training, the same way, in its own folder:

```bash
# run 3: the J++ lens
WORK=/workspace/lenses/olmo-3-7b-midtrain-end FIT=1 nohup jpp_evals/run_pod.sh olmo-3-7b-midtrain-end > /workspace/lenses/run3.log 2>&1 &
# run 4: the J-lens, in run 3's folder, once run 3 is uploaded and its sums are freed
WORK=/workspace/lenses/olmo-3-7b-midtrain-end FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b-midtrain-end > /workspace/lenses/run4.log 2>&1 &
```

`nohup` keeps a run alive if your connection drops. If a run stops for any reason, rerun the same command. It resumes: finished
steps are skipped, and the shards already fitted are kept.

## 4. Watch it

```bash
tail -f /workspace/lenses/run1.log   # or run2 to run4
```

- **Progress:** each block prints `N prompts: change per prompt x, smoothed y (stop below 0.002)`.
- **Speed:** expect about 14 to 15 minutes per block. The base model's fits stopped between 550 and 650 prompts, and this one may
  differ.
- **Normal:** GPU use drops to 0% for 1 to 3 minutes between blocks, while the model reloads and the convergence check runs on
  the CPU.
- **Abnormal:**
  - GPU at 0% for more than about 10 minutes.
  - A line `... failed (exit N)`, followed by the end of that step's log, which is in `$WORK/fits/<key>/<step>.log`.
  - In both cases, read the step log. A crash can simply be rerun. If the disk is full, stop and report: never delete the
    `artifacts/` of a fit that is still running.

## 5. Check the outputs, after each run

With `K` the model's key (`olmo-3-7b-think` or `olmo-3-7b-midtrain-end`), `<prefix>` its file prefix (`olmo7bthink` or
`olmo7bmidend`), and `<N>` the number of prompts the fit stopped at:

- **The lens:**
  - J++ (runs 1 and 3): `$WORK/fits/$K/<prefix>_jpp_n<N>.pt`, with its `_expert_weights.json`.
  - J-lens (runs 2 and 4): `$WORK/fits/$K/<prefix>_jlens_n<N>.pt`.
- **The stopping record:** `$WORK/fits/$K/<prefix>_experts_conv1000.convergence.csv` (J++) or
  `<prefix>_jfit_conv1000.convergence.csv` (J-lens), one row per block. The last smoothed change must be under 0.002, unless
  the fit ran all 1000 prompts.
- **The scores:** `$WORK/out_fits/summary.md`.
  - Rows: `logit` and every fitted lens of that model. After its J-lens run, that is the J++ lens and the J-lens together.
  - The end of mid-training is a base checkpoint close to the released model, so its logit lens will probably land near the
    released model's filtered recall@10 of about 33, and its held-out split near 220 items. There is no earlier run of this
    checkpoint, so a gap is a thing to report, not a failure.
  - Every fitted lens should score above the logit lens. If not, report it rather than rerunning.
- **Fewer scored items is expected for Think.** The evals give plain-text prompts with no chat template, and a Think model may answer
  with its reasoning first. So expect it to get fewer multihop, multilingual and poetry items right, and so fewer scored items.
  Typo and association are always kept. Report the count from `$WORK/fits/$K/correctness.csv`.
- **The hashes:** `sha256sum $WORK/fits/$K/*_jpp_n*.pt $WORK/fits/$K/*_jlens_n*.pt`.

## 6. Upload, and check the upload

Upload to the private repo `debanshd/jspace-omni-jpp-runs`: Think under `olmo-3-7b_think_conv/`, the end of mid-training under
`olmo-3-7b_midtrain_end_conv/`. Log in with a write token
(`huggingface-cli login`, or `HF_TOKEN` in the environment). Never print or commit the token.

```bash
K=olmo-3-7b-think; DEST=olmo-3-7b_think_conv   # runs 3 and 4: K=olmo-3-7b-midtrain-end DEST=olmo-3-7b_midtrain_end_conv
huggingface-cli upload debanshd/jspace-omni-jpp-runs $WORK/fits/$K $DEST/fits --repo-type model \
  --exclude "artifacts/*" "*_experts.pt" --commit-message "OLMo 3 7B ($K): lens fitted to convergence, the fit"
huggingface-cli upload debanshd/jspace-omni-jpp-runs $WORK/out_fits $DEST/out_fits --repo-type model \
  --exclude "lenses/*" --commit-message "OLMo 3 7B ($K): the J++ post's evals"
```

Then compare the sha256 the Hub reports for each uploaded `.pt` with the local one (the file's page, or the `X-Linked-Etag` header
of its `resolve` URL). Only once they match, free the disk:
- **After a J++ run (1 or 3):** delete only `$WORK/fits/$K/artifacts`. Keep the folder and every other file in it: the J-lens
  run needs its grading, its router and its J++ lens.
- **After a J-lens run (2 or 4):** `rm -rf $WORK/fits/$K/artifacts $WORK/fits/$K/*_experts.pt`.

## 7. Stop the pod

As soon as the last run is uploaded and checked, stop the pod: `runpodctl stop pod $RUNPOD_POD_ID` on the pod, or the RunPod console.
Stopping keeps the volume. Terminate only if nothing on it is still needed. If a run fails and you cannot fix it right away, stop
the pod rather than leave it idle. The volume keeps the shards, so the same command resumes later.

## 8. Report back

For each run:
- the prompts it stopped at, and the last smoothed change;
- the wall time per step (`$WORK/fits/$K/timings.json`, `$WORK/out_fits/$K/timings.json`);
- the `summary.md` table, and the number of scored items;
- the sha256 of each lens, and the Hugging Face commit;
- any deviation from these instructions.

The results then go into PR B: a commit under `jpp_runs/` with the summary tables, convergence CSVs and timings. The lens files
stay on Hugging Face.
