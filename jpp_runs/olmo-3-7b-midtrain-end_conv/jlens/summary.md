# J++ post evals: omni J-lenses and Neuronpedia baselines

jpp_lens d7efc0d. Recall in % of items (item weighting), best rank over the seven layers; probe-swap at

the scale with the best top-1 rate. `filtered`: Readout Filtering on (the post's J++ scoring); `full`: the whole vocabulary

(the post's J-lens and R-lens scoring). The post, Qwen3.6-27B: J-lens 35.7, R-lens 37.7, J++ 55.2 recall@10.

| model | lens | filtered_macro_r@1 | filtered_macro_r@10 | multihop_r@10 | multilingual_r@10 | typo_r@10 | association_r@10 | poetry_r@10 | full_macro_r@1 | full_macro_r@10 | swap_top1 | swap_top1_hits | swap_top5 | swap_scale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| olmo-3-7b-midtrain-end | logit | 11.8 | 27.6 | 42.9 | 52.1 | 36.4 | 6.5 | 0.0 | 11.6 | 27.3 | 18.4 | 7.0/38.0 | 50.0 | 2.0 |
| olmo-3-7b-midtrain-end | olmo7bmidend_jlens_n1000 | 11.7 | 34.6 | 57.1 | 55.1 | 55.8 | 5.2 | 0.0 | 10.4 | 30.0 | 55.3 | 21.0/38.0 | 75.0 | 2.0 |
| olmo-3-7b-midtrain-end | olmo7bmidend_jpp_n625 | 22.4 | 43.5 | 53.6 | 61.3 | 92.2 | 10.4 | 0.0 | 19.8 | 42.3 | 55.3 | 21.0/38.0 | 71.4 | 1.0 |

Wall time per step, seconds:

- olmo-3-7b-midtrain-end: fetch_lenses 0, readout_filtered 22, readout_full 22, probe_swap 53
