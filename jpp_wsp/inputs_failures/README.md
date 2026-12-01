`model_correctness.csv`: the 50% fit's grading (`../inputs/model_correctness.csv`) with the `allenai/Olmo-3-1025-7B` column
flipped for experiment 4 (RULE4.md): the 245 items the 50% model got wrong are True, those it got right and the ungraded ones are
False, so the harness's correctness filter keeps exactly the failures. The Qwen column is unchanged. `correctness.csv` is the 50%
grading unchanged, for reading only.
