# Executor instructions: OLMo 3 7B lenses at 100%, 75% and 50% of training, and the Think model

**Goal.** Fit these lenses from scratch for checkpoints of `allenai/Olmo-3-1025-7B`, score them with the J++ post's evals, and
upload the lenses and scores to Hugging Face.

| run | checkpoint (key) | revision | lens |
|---|---|---|---|
| 1 | `olmo-3-7b`: the released model, 100% | `main` | J-lens |
| 2 | `olmo-3-7b-50pct`: 50% (3.04T of 6.08T tokens) | `stage1-step725000` | J-lens |
| 3 | `olmo-3-7b-75pct`: 75% (4.56T of 6.08T tokens) | `stage1-step1087000` | J++ lens |
| 4 | `olmo-3-7b-75pct` | `stage1-step1087000` | J-lens, in the same folder as run 3 |
| 5 | `olmo-3-7b-think`: `allenai/Olmo-3-7B-Think`, post-trained (after 100%) | `main` (`d97e442`) | J++ lens |
| 6 | `olmo-3-7b-think` | `main` (`d97e442`) | J-lens, in the same folder as run 5 |

The 100% and 50% checkpoints already have converged J++ lenses from earlier runs, so they need only the J-lens. The 75%
checkpoint and the Think model have nothing yet, so each gets both lenses. Runs 3 and 4 share one work folder, and so do runs 5
and 6: the J-lens run then reuses the J++ run's correctness grading and router, and its scoring step scores both lenses on the
same held-out items.

The Think model is a separate repo, the last stage of the Think post-training line (SFT, then DPO, then RL), built on the
released base model. Its weights are about 24% from the base, nearly all from SFT; DPO and RL each move them by under 0.2%, so
this one model stands for the whole line. The runs can go in any order; runs 1 and 2 matter most to the transfer study, then
5 and 6, then 3 and 4.

**The code.** `jpp_evals/` on branch `pr-b-olmo-jpp` (PR B, #18), at the commit that adds these instructions for 75% or later.
It runs in the J++ post's harness. Every fit adds blocks of 25 prompts until Neuronpedia's convergence rule stops it: at least
100 prompts, at most 1000.
- J++ lens: the LRP backward pass and the J++ expert weights (`FIT=1`).
- J-lens: the standard backward pass, pooled (`FIT=1 LENS=j`).

Do not change the prompts, the thresholds or the settings. If something forces a change, stop and report it.

## 1. The pod (RunPod)

- **GPU:** one with at least 80 GB: H100, H200 or RTX PRO 6000. The earlier OLMo J++ fits ran on an RTX PRO 6000 at about 870 s
  per block.
- **Image:** `runpod/pytorch:1.4.1-cu1281-torch280-ubuntu2404`. The harness needs a CUDA 12.8 driver.
- **RAM:** 128 GB or more. The convergence check holds about 50 GB of sums in CPU memory for this model.
- **Disk:** at least 750 GB on the volume that holds `WORK`.
  - Each 25-prompt block writes its own sums checkpoint: 31 layers × 8 experts × 4096² in fp32, about 16.6 GB. A fit that runs
    to 1000 prompts writes 40 of them.
  - Run one fit at a time. Free a fit's `artifacts/` only once its lens is built and uploaded (step 6). Before run 4, that
    means freeing run 3's.
  - After the first block, check the real size with `du -sh $WORK/fits/*/artifacts`. If it is far from 16.6 GB, recompute the
    disk you need before going on.
- **Name:** `jspace-olmo7b-lenses-conv`, so its purpose is obvious in the pod list.
- **Cost:** about 5 to 7 hours per run, 30 to 42 hours for all six. The runs can also go to separate pods, one per checkpoint.
  Never leave a pod idle: see step 7.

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

Runs 1 and 2 each get a fresh `WORK`. A folder holding other fits would get them re-scored with this run. Runs 3 and 4 share one
folder on purpose.

```bash
cd /workspace/repo
export PRUNE=0
mkdir -p /workspace/lenses
# run 1: the released model's J-lens
WORK=/workspace/lenses/olmo-3-7b FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b > /workspace/lenses/run1.log 2>&1 &
```

Start each next run only once the one before has finished and its upload is checked (steps 5 and 6):

```bash
# run 2: the 50% checkpoint's J-lens
WORK=/workspace/lenses/olmo-3-7b-50pct FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b-50pct > /workspace/lenses/run2.log 2>&1 &
# run 3: the 75% checkpoint's J++ lens (no LENS: J++ is the default)
WORK=/workspace/lenses/olmo-3-7b-75pct FIT=1 nohup jpp_evals/run_pod.sh olmo-3-7b-75pct > /workspace/lenses/run3.log 2>&1 &
# run 4: the 75% checkpoint's J-lens, in run 3's folder. First free run 3's sums, once its upload is checked (step 6).
WORK=/workspace/lenses/olmo-3-7b-75pct FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b-75pct > /workspace/lenses/run4.log 2>&1 &
# run 5: the Think model's J++ lens
WORK=/workspace/lenses/olmo-3-7b-think FIT=1 nohup jpp_evals/run_pod.sh olmo-3-7b-think > /workspace/lenses/run5.log 2>&1 &
# run 6: the Think model's J-lens, in run 5's folder. First free run 5's sums, once its upload is checked (step 6).
WORK=/workspace/lenses/olmo-3-7b-think FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b-think > /workspace/lenses/run6.log 2>&1 &
```

`nohup` keeps a run alive if your connection drops. If a run stops for any reason, rerun the same command. It resumes: finished
steps are skipped, and the shards already fitted are kept.

## 4. Watch it

```bash
tail -f /workspace/lenses/run1.log   # or run2 to run6
```

- **Progress:** each block prints `N prompts: change per prompt x, smoothed y (stop below 0.002)`.
- **Speed:** expect about 14 to 15 minutes per block. A fit usually stops somewhere between 500 and 700 prompts. The J++ fits of
  the 100% and 50% checkpoints stopped at 650 and 625, and Neuronpedia's J-lens of the released model at 568.
- **Normal:** GPU use drops to 0% for 1 to 3 minutes between blocks, while the model reloads and the convergence check runs on
  the CPU.
- **Abnormal:**
  - GPU at 0% for more than about 10 minutes.
  - A line `... failed (exit N)`, followed by the end of that step's log, which is in `$WORK/fits/<key>/<step>.log`.
  - In both cases, read the step log. A crash can simply be rerun. If the disk is full, stop and report: never delete the
    `artifacts/` of a fit that is still running.

## 5. Check the outputs, after each run

`<prefix>` is `olmo7b` (100%), `olmo7b50pct` (50%), `olmo7b75pct` (75%) or `olmo7bthink` (Think), and `<N>` is the number of
prompts the fit stopped at.

- **The lens:**
  - J-lens: `$WORK/fits/<key>/<prefix>_jlens_n<N>.pt`.
  - J++ lens (runs 3 and 5): `$WORK/fits/<key>/<prefix>_jpp_n<N>.pt`, with its `_expert_weights.json`.
- **The stopping record:** `$WORK/fits/<key>/<prefix>_jfit_conv1000.convergence.csv` (J-lens) or
  `<prefix>_experts_conv1000.convergence.csv` (J++), one row per block. The last smoothed change must be under 0.002, unless
  the fit ran all 1000 prompts.
- **The scores:** `$WORK/out_fits/summary.md`.
  - Rows: `logit`, `np_olmo-3-7b_jlens` (released model only), and every fitted lens of that checkpoint. After runs 4 and 6
    that is the checkpoint's J++ lens and J-lens together.
  - The logit lens should land near the earlier runs: filtered recall@10 about 33 (100%) and 28 (50%). 75% has no earlier
    run, so expect it between the two.
  - The held-out split should be about 220 items (100%) and 198 (50%). 75% and Think have no reference.
  - Think: the evals give plain-text prompts with no chat template, and a Think model may answer with its reasoning first. So
    expect it to get fewer multihop, multilingual and poetry items right, and so fewer scored items. Typo and association are
    always kept. Report the count from `correctness.csv`; this is expected, not a failure.
  - Every fitted lens should score above the logit lens.
  - If any of these is far off, report it rather than rerunning.
- **The hashes:** `sha256sum $WORK/fits/<key>/*_jlens_n*.pt $WORK/fits/<key>/*_jpp_n*.pt`.

## 6. Upload, and check the upload

Upload to the private repo `debanshd/jspace-omni-jpp-runs`. Log in with a write token (`huggingface-cli login`, or `HF_TOKEN` in
the environment). Never print or commit the token.

- Runs 1 and 2 go under `olmo-3-7b_jlens_conv/<key>/`.
- Runs 3 and 4 go under `olmo-3-7b_75pct_conv/`.
- Runs 5 and 6 go under `olmo-3-7b_think_conv/`.

```bash
K=olmo-3-7b; DEST=olmo-3-7b_jlens_conv/$K      # run 2: K=olmo-3-7b-50pct; runs 3-4: K=olmo-3-7b-75pct DEST=olmo-3-7b_75pct_conv
                                                # runs 5-6: K=olmo-3-7b-think DEST=olmo-3-7b_think_conv
huggingface-cli upload debanshd/jspace-omni-jpp-runs $WORK/fits/$K $DEST/fits --repo-type model \
  --exclude "artifacts/*" "*_experts.pt" --commit-message "OLMo 3 7B ($K): lens fitted to convergence, the fit"
huggingface-cli upload debanshd/jspace-omni-jpp-runs $WORK/out_fits $DEST/out_fits --repo-type model \
  --exclude "lenses/*" --commit-message "OLMo 3 7B ($K): the J++ post's evals"
```

Then compare the sha256 the Hub reports for each uploaded `.pt` with the local one (the file's page, or the `X-Linked-Etag` header
of its `resolve` URL). Only once they match, free the disk:
- **Runs 1, 2, 4 and 6:** `rm -rf $WORK/fits/$K/artifacts $WORK/fits/$K/*_experts.pt`.
- **Runs 3 and 5:** delete only `$WORK/fits/$K/artifacts` before starting the J-lens run (4 or 6). Keep the folder and every
  other file in it: the J-lens run needs its grading, its router and its J++ lens.

## 7. Stop the pod

As soon as the last run is uploaded and checked, stop the pod: `runpodctl stop pod $RUNPOD_POD_ID` on the pod, or the RunPod
console. Stopping keeps the volume. Terminate only if nothing on it is still needed. If a run fails and you cannot fix it right
away, stop the pod rather than leave it idle. The volume keeps the shards, so the same command resumes later.

## 8. Report back

For each run:
- the prompts it stopped at, and the last smoothed change;
- the wall time per step (`$WORK/fits/<key>/timings.json`, `$WORK/out_fits/<key>/timings.json`);
- the `summary.md` table;
- the sha256 of each lens, and the Hugging Face commit;
- any deviation from these instructions.

The results then go into PR B: a commit under `jpp_runs/` with the summary tables, convergence CSVs and timings. The lens files
stay on Hugging Face.
