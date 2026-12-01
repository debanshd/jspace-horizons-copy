# J++ post evals: omni J-lenses and Neuronpedia baselines

jpp_lens d7efc0d. Recall in % of items (item weighting), best rank over the seven layers; probe-swap at

the scale with the best top-1 rate. `filtered`: Readout Filtering on (the post's J++ scoring); `full`: the whole vocabulary

(the post's J-lens and R-lens scoring). The post, Qwen3.6-27B: J-lens 35.7, R-lens 37.7, J++ 55.2 recall@10.

| model | lens | filtered_macro_r@1 | filtered_macro_r@10 | multihop_r@10 | multilingual_r@10 | typo_r@10 | association_r@10 | poetry_r@10 | full_macro_r@1 | full_macro_r@10 | swap_top1 | swap_top1_hits | swap_top5 | swap_scale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| olmo-3-7b-think | logit | 13.3 | 29.3 | 68.8 | 40.0 | 36.4 | 1.3 | 0.0 | 13.1 | 27.8 | 10.3 | 4.0/39.0 | 50.0 | 4.0 |
| olmo-3-7b-think | olmo7bthink_jlens_n1000 | 12.2 | 32.4 | 68.8 | 35.0 | 57.1 | 1.3 | 0.0 | 10.9 | 29.4 | 28.2 | 11.0/39.0 | 53.1 | 2.0 |

Wall time per step, seconds:

- olmo-3-7b-think: fetch_lenses 0, readout_filtered 19, readout_full 22, probe_swap 38
