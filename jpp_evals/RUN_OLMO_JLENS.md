# Executor instructions: plain J-lenses for OLMo 3 7B at 100% and 50% of training

**Goal.** Fit a J-lens from scratch for two checkpoints of `allenai/Olmo-3-1025-7B`:
- `olmo-3-7b`: `main`, the released model (100%).
- `olmo-3-7b-50pct`: `stage1-step725000` (50%).

Then score both with the J++ post's evals, and upload the lenses and scores to Hugging Face. The code is `jpp_evals/` on branch
`pr-b-olmo-jpp` (PR B, #18) at commit `48a0f83` or later. Fitting: the J++ post's harness, standard gradients (`--lens j`), blocks
of 25 prompts until Neuronpedia's convergence rule stops it, from 100 to at most 1000 prompts. Do not change the prompts, the
thresholds or the settings. If something forces a change, stop and report it.

## 1. The pod (RunPod)

- **GPU:** one with at least 80 GB: H100, H200 or RTX PRO 6000. The earlier OLMo J++ fits ran on an RTX PRO 6000 at about 870 s
  per block.
- **Image:** `runpod/pytorch:1.4.1-cu1281-torch280-ubuntu2404`. The harness needs a CUDA 12.8 driver.
- **RAM:** 128 GB or more. The convergence check holds about 50 GB of sums in CPU memory for this model.
- **Disk:** at least 750 GB on the volume that holds `WORK`.
  - Each 25-prompt block writes its own sums checkpoint: 31 layers × 8 experts × 4096² in fp32, about 16.6 GB. A fit that runs
    to 1000 prompts writes 40 of them.
  - Fit the two checkpoints one at a time, and free the first one's `artifacts/` only after its upload is checked (step 6).
  - After the first block, check the real size with `du -sh $WORK/fits/*/artifacts`. If it is far from 16.6 GB, recompute the
    disk you need before going on.
- **Name:** `jspace-olmo7b-jlens-conv`, so its purpose is obvious in the pod list.
- **Cost:** about 5 to 7 hours per checkpoint, 10 to 14 hours in all. Never leave the pod idle: see step 7.

## 2. Set up

```bash
git clone -b pr-b-olmo-jpp https://github.com/debanshd/jspace-horizons-copy.git /workspace/repo   # needs read access
cd /workspace/repo && git log --oneline -1                                                       # 48a0f83 or later
# Threads at the pod's CPU quota: the container sees the host's cores, and oversubscribing slows the CPU-side steps
Q=$(awk -v n="$(nproc)" '{ if ($1 == "max") print n; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max 2>/dev/null || nproc)
export OMP_NUM_THREADS=$Q MKL_NUM_THREADS=$Q
```

`run_pod.sh` installs `uv`, checks out the harness (`safety-research/jpp_lens` at `d7efc0d`) and builds its environment. Every
model and file it downloads is public, so the run itself needs no token. Only the upload in step 6 does.

## 3. Run, one checkpoint at a time

Give each checkpoint its own fresh `WORK`. A `WORK` that already holds other fits, J++ lenses for example, would get them
re-scored with this run.

```bash
cd /workspace/repo
export PRUNE=0
WORK=/workspace/jlens/olmo-3-7b FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b > /workspace/jlens/olmo-3-7b.log 2>&1 &
```

When that checkpoint has finished and its upload is checked (steps 5 and 6), run the second one the same way:

```bash
WORK=/workspace/jlens/olmo-3-7b-50pct FIT=1 LENS=j nohup jpp_evals/run_pod.sh olmo-3-7b-50pct > /workspace/jlens/olmo-3-7b-50pct.log 2>&1 &
```

`nohup` keeps the run alive if your connection drops. If the run stops for any reason, rerun the same command. It resumes:
finished steps are skipped, and the shards already fitted are kept.

## 4. Watch it

```bash
tail -f /workspace/jlens/olmo-3-7b.log
```

- **Progress:** each block prints `N prompts: change per prompt x, smoothed y (stop below 0.002)`.
- **Speed:** expect about 14 to 15 minutes per block. The fit usually stops somewhere between 500 and 700 prompts. The J++ fits
  stopped at 650 and 625, and Neuronpedia's J-lens of the released model at 568.
- **Normal:** GPU use drops to 0% for 1 to 3 minutes between blocks, while the model reloads and the convergence check runs on
  the CPU.
- **Abnormal:**
  - GPU at 0% for more than about 10 minutes.
  - A line `... failed (exit N)`, followed by the end of that step's log, which is in `$WORK/fits/<key>/<step>.log`.
  - In both cases, read the step log. A crash can simply be rerun. If the disk is full, stop and report: never delete the
    `artifacts/` of a fit that is still running.

## 5. Check the outputs, for each checkpoint

- **The lens:** `$WORK/fits/<key>/<prefix>_jlens_n<N>.pt`, with `<prefix>` `olmo7b` or `olmo7b50pct` and `<N>` the prompts the
  fit stopped at.
- **The stopping record:** `$WORK/fits/<key>/<prefix>_jfit_conv1000.convergence.csv`, one row per block. The last smoothed
  change must be under 0.002, unless the fit ran all 1000 prompts.
- **The scores:** `$WORK/out_fits/summary.md`.
  - Rows: `logit`, `np_olmo-3-7b_jlens` (released model only) and `<prefix>_jlens_n<N>`.
  - The logit lens should land near the earlier runs: filtered recall@10 about 33 (released) and 28 (50%).
  - The held-out split should be about 220 items (released) and 198 (50%).
  - The new J-lens should score above the logit lens.
  - If any of these is far off, report it rather than rerunning.
- **The hashes:** `sha256sum $WORK/fits/<key>/*_jlens_n*.pt`.

## 6. Upload, and check the upload

Upload to the private repo `debanshd/jspace-omni-jpp-runs` under `olmo-3-7b_jlens_conv/<key>/`. Log in with a write token
(`huggingface-cli login`, or `HF_TOKEN` in the environment). Never print or commit the token.

```bash
K=olmo-3-7b   # or olmo-3-7b-50pct
huggingface-cli upload debanshd/jspace-omni-jpp-runs $WORK/fits/$K olmo-3-7b_jlens_conv/$K/fits --repo-type model \
  --exclude "artifacts/*" "*_experts.pt" --commit-message "OLMo 3 7B ($K): J-lens fitted to convergence (LENS=j), the fit"
huggingface-cli upload debanshd/jspace-omni-jpp-runs $WORK/out_fits olmo-3-7b_jlens_conv/$K/out_fits --repo-type model \
  --exclude "lenses/*" --commit-message "OLMo 3 7B ($K): J-lens fitted to convergence (LENS=j), the J++ post's evals"
```

Then compare the sha256 the Hub reports for the uploaded `.pt` with the local one (the file's page, or the `X-Linked-Etag` header
of its `resolve` URL). Only once they match, free the disk with `rm -rf $WORK/fits/$K/artifacts $WORK/fits/$K/*_experts.pt`.

## 7. Stop the pod

As soon as both checkpoints are uploaded and checked, stop the pod: `runpodctl stop pod $RUNPOD_POD_ID` on the pod, or the RunPod
console. Stopping keeps the volume. Terminate only if nothing on it is still needed. If a run fails and you cannot fix it right
away, stop the pod rather than leave it idle. The volume keeps the shards, so the same command resumes later.

## 8. Report back

For each checkpoint:
- the prompts it stopped at, and the last smoothed change;
- the wall time per step (`$WORK/fits/<key>/timings.json`, `$WORK/out_fits/<key>/timings.json`);
- the `summary.md` table;
- the lens's sha256 and the Hugging Face commit;
- any deviation from these instructions.
