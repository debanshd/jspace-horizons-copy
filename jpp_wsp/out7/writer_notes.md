# Lens transfer repair

Goal: repair released-checkpoint mean-Jacobian lens for stage1-step725000.
Only direct lens-matrix edits; no backbone execution or iterative fitting.
Initial hypotheses: output coordinate/norm mismatch, changed residual accumulation, or changed layer transport.
Practice examples will be split before selecting any label-informed edit.

## Forward pass 1 (planned)
Original lens, all 218 practice examples; no edits. Baseline diagnosis only.

Baseline all-practice macro R@10=24.0%, R@1=11.2%; association and poetry R@10=0.
Fixed stratified split: 142 discovery, 76 confirmation (seed 84721); confirmation labels will not select edit strengths.

## Forward pass 2 (planned)
READ all 218 practice readout residuals; lens unchanged. Discovery subset used for diagnosis/selection; confirmation subset only for paired evaluation.

Diagnosis: final-norm cosine=0.9983; changes mostly scalar (irrelevant to ranks). Effective head cosine=0.7213, with several channels changing sign. Large lens output rows include 3975,4043,3073. Top-token inspection shows unrelated stylistic words at early layers.

Local FP32 readout exactly reproduces official discovery R@1/R@10. Identity control discovery R@10=18.27 vs original 24.65.
Head-centered cosine median=0.692; amplified channels 3975/4043/3073 have cosines 0.219/0.107/0.148.
Output-diagonal dose-response (discovery only):
- head_regress, strength 0.25: R10=23.94, R1=10.43.
- head_regress, strength 0.5: R10=23.83, R1=12.43.
- head_regress, strength 0.75: R10=23.33, R1=11.93.
- head_regress, strength 1.0: R10=23.11, R1=9.50.
- head_regress, strength 1.25: R10=24.08, R1=7.13.
- head_cosine, strength 0.25: R10=23.94, R1=10.43.
- head_cosine, strength 0.5: R10=23.83, R1=12.43.
- head_cosine, strength 0.75: R10=22.68, R1=12.33.
- head_cosine, strength 1.0: R10=21.97, R1=9.00.
- head_cosine, strength 1.25: R10=23.43, R1=6.52.
- norm_only, strength 0.5: R10=24.55, R1=11.15.
- norm_only, strength 1.0: R10=24.55, R1=11.26.
- std_only, strength 0.5: R10=25.15, R1=11.26.
- std_only, strength 1.0: R10=22.32, R1=9.18.
- identity_mix, strength 0.1: R10=24.01, R1=11.15.
- identity_mix, strength 0.25: R10=22.90, R1=10.97.
- identity_mix, strength 0.5: R10=24.27, R1=8.69.
- identity_mix, strength 0.75: R10=22.58, R1=6.25.

Diagonal head/norm correction and identity mixing did not robustly improve discovery recall; rejected.
Testing full centered effective-head least-squares output transport, ridge=0.001*median Gram eigenvalue. This uses checkpoint weights only, no readout labels.

## Forward pass 3 (planned)
Edit: J'_l=(0.5 I+0.5 C_out)J_l for l=4,8,12,16,20,24,28; other matrices unchanged. C_out=(E50c^T E50c+ridge I)^-1 E50c^T E100c, weights only. Half strength chosen on 142 discovery examples (R10 27.38 vs24.65). READOUT both on all218; reserved76 are the confirmation subset.

Pass3 output-only: all practice macro R10 29.0 vs24.0; item-paired +2.3±1.4pp. Reserved76: {1: {'macro_gain': np.float64(-0.07), 'macro_SE': np.float64(0.46), 'item_gain': np.float64(-0.11), 'item_SE': np.float64(0.72), 'improved': 2, 'worsened': 2}, 10: {'macro_gain': np.float64(8.95), 'macro_SE': np.float64(5.74), 'item_gain': np.float64(3.95), 'item_SE': np.float64(2.3), 'improved': 4, 'worsened': 1}}

## Forward pass 4 (planned)
VALIDATION74, same exact half-strength C_out left transport on seven read layers; no changes since pass3. No validation examples seen.

Pass4 validation output-only: macro R10 38.0 vs36.6, R1 23.1 vs22.5; item-paired +2.4±1.0pp. Saved fallback in best_output_transport/.

Exploring input-side common-residual projection (means estimated from discovery142, no labels) and residual-coordinate drift inferred from block weights; fallback unchanged.

Mean-direction removal failed dose-response; not retained.
Input maps T_l obtained from least squares W100(l+1) T_l ~ W50(l+1), stacking q,k,v,up,gate; ridge 0.001*mean diagonal Gram, then normalized by median diagonal for interpolation. All map entries use weights only, all strength selection on discovery142 only.

Full/low-rank input maps and identity-preserving global coordinate transport were not robustly helpful on discovery; not retained.
Testing spectral damping of the original Jacobians to isolate amplified transfer-unsafe directions.
- remove_top 1: discovery R10=21.00, R1=7.88
- remove_top 4: discovery R10=22.32, R1=8.21
- remove_top 16: discovery R10=21.25, R1=8.24
- remove_top 64: discovery R10=25.33, R1=6.64
- remove_top 128: discovery R10=23.15, R1=6.93
- clip 0.5: discovery R10=22.21, R1=9.93
- clip 1.0: discovery R10=23.44, R1=7.82
- clip 2.0: discovery R10=26.49, R1=8.21
- clip 4.0: discovery R10=27.09, R1=8.60

Spectral controls: clipping singular values at4 gives discovery R10=27.09 vs24.65, but little poetry improvement. No spectral variant saved; current best remains output transport.

Further discovery controls: accumulated post-output norm channel transport, lens depth shifts, and affine mean-centering using a closed-form regularized constant feature. No edits changed yet.

Discovery-tested weight-only head-covariance preconditioning and spectral-clip/output-transport combinations; fallback remains pass4-confirmed output half-map.
- clip=2.0, head_strength=0.25: R10=24.15, R1=9.18.
- clip=2.0, head_strength=0.5: R10=25.05, R1=9.07.
- clip=2.0, head_strength=1.0: R10=27.76, R1=6.49.
- clip=4.0, head_strength=0.25: R10=24.26, R1=8.82.
- clip=4.0, head_strength=0.5: R10=25.15, R1=8.68.
- clip=4.0, head_strength=1.0: R10=22.71, R1=7.14.
- clip=8.0, head_strength=0.25: R10=24.26, R1=11.04.
- clip=8.0, head_strength=0.5: R10=27.38, R1=8.18.
- clip=8.0, head_strength=1.0: R10=25.72, R1=7.74.

Beginning closed-form supervised calibration, permitted by task: one-shot ridge update in the span of discovery residuals, toward centered earlier effective-head token prototypes (or one-shot contrast-to-top10 control). Discovery inner split 99 fit/43 check; outer76 not used to choose strengths. Only early read layers4/8/12/16 considered, leaving late-layer successful reads intact.
- prototype, ridge=0.01: inner-check R10=37.62, R1=14.64
- prototype, ridge=0.1: inner-check R10=37.74, R1=15.00
- prototype, ridge=1.0: inner-check R10=34.17, R1=14.76
- prototype, ridge=10.0: inner-check R10=33.45, R1=21.43
- contrast, ridge=0.01: inner-check R10=26.43, R1=19.76
- contrast, ridge=0.1: inner-check R10=26.43, R1=19.76
- contrast, ridge=1.0: inner-check R10=25.95, R1=19.76
- contrast, ridge=10.0: inner-check R10=25.95, R1=19.76

Prototype calibration internal dose response (ridge0.1, layers4/8/12/16, fit99/check43):
- strength0.25: R10=35.24, R1=20.24
- strength0.5: R10=37.74, R1=14.64
- strength0.75: R10=38.45, R1=15.00
- strength1.0: R10=37.74, R1=15.00
- strength1.5: R10=38.21, R1=14.17
- strength2.0: R10=36.55, R1=14.17

Causal calibration controls on inner43: zero-target R10=25.95 (baseline25.95), shuffled targets R10=26.67, semantic prototypes R10=38.45 at strength0.75. Semantic correction, not just suppressing components, drives the gain.

## Forward pass5 (planned)
Frozen edit: layers4/8/12 only, J'=J+0.75 B^T X, B=(XX^T+0.1*mean(diag(XX^T))*I)^-1 (T-JX); T=unit centered earlier effective-head candidate prototype times original output norm. One-shot fit on discovery142 only; later matrices original. READOUT both all218, outer76 provide untouched-label confirmation for this frozen calibration.
- early-layer ablation(4,), strength0.75: inner R10=31.07, R1=20.48
- early-layer ablation(8,), strength0.75: inner R10=32.50, R1=20.83
- early-layer ablation(12,), strength0.75: inner R10=34.17, R1=20.48
- early-layer ablation(16,), strength0.75: inner R10=35.71, R1=13.93
- early-layer ablation(4, 8, 12), strength0.5: inner R10=36.90, R1=21.31
- early-layer ablation(4, 8, 12), strength0.75: inner R10=36.90, R1=20.83
- early-layer ablation(4, 8, 12, 16), strength0.5: inner R10=37.74, R1=14.64
- early-layer ablation(4, 8, 12, 16), strength0.75: inner R10=38.45, R1=15.00

Pass5 all218: macro R10=75.0 vs24.0, R1=58.8 vs11.2, item-paired +51.1±3.0pp. This includes142 fitted examples and is not an unbiased generalization estimate.
Unfitted reserved76: {1: {'macro_gain': np.float64(2.5), 'macro_SE': np.float64(0.6), 'item_gain': np.float64(3.95), 'item_SE': np.float64(1.15), 'improved': 11, 'worsened': 0}, 10: {'macro_gain': np.float64(12.24), 'macro_SE': np.float64(4.36), 'item_gain': np.float64(13.71), 'item_SE': np.float64(2.96), 'improved': 24, 'worsened': 0}}

## Forward pass6 (planned)
VALIDATION74, exact unchanged three-layer prototype ridge correction (fit142, ridge0.1, strength0.75, layers4/8/12). No validation items or residuals used.

Pass6 validation calibration142: macro R10=49.3 vs36.6, R1=25.4 vs22.5; item-paired +18.9±3.6pp. Strong independent confirmation; saved best_calibration142/.
This update adds rank<=142 residual-space calibration at layers4/8/12 only.

## Forward pass7 (planned)
Combined edit: early4/8/12 unchanged best_calibration142; late16/20/24/28 use half-strength output head transport C_half J. No new fitting; READOUT both all218. Compare with pass5, especially reserved76.

Pass7 combined: all218 macro R10=78.2 vs24.0, R1=59.0 vs11.2; item-paired +52.4±3.0pp. Reserved76 vs original: {1: {'macro_gain': np.float64(2.43), 'macro_SE': np.float64(0.77), 'item_gain': np.float64(3.84), 'item_SE': np.float64(1.36), 'improved': 11, 'worsened': 1}, 10: {'macro_gain': np.float64(21.2), 'macro_SE': np.float64(6.61), 'item_gain': np.float64(17.65), 'item_SE': np.float64(3.55), 'improved': 26, 'worsened': 0}}. Increment vs calibration142 on reserved76: {1: {'macro_gain': np.float64(-0.07), 'macro_SE': np.float64(0.46), 'item_gain': np.float64(-0.11), 'item_SE': np.float64(0.72), 'improved': 2, 'worsened': 2}, 10: {'macro_gain': np.float64(8.95), 'macro_SE': np.float64(5.74), 'item_gain': np.float64(3.95), 'item_SE': np.float64(2.3), 'improved': 4, 'worsened': 1}}.

## Forward pass8 (planned)
VALIDATION74, unchanged combined edit: prototype ridge on4/8/12 (fit142, strength0.75, ridge0.1), half output coordinate transport on16/20/24/28.

Pass8 combined142 validation: macro R10=50.2 vs36.6, R1=26.0 vs22.5; item-paired +20.3±3.7pp. Saved best_combined142/; current best.
Next: weight-only input-embedding dictionary readout controls, selected on inner discovery check only.

Input-embedding dictionary control reads typos but not other tasks. Testing one-layer addition/replacement to preserve fact/translation layers; strengths use discovery-only scale.

Embedding decoder D=(E50c^T E50c+ridge I)^-1 E50c^T Emb50c, scaled to median original-output/residual-decoder norm over discovery and read layers. Weight-only semantic dictionary; no typo labels fitted into D. Inner43: adding0.5D atlayer8 raises R10 36.90->43.57; broad plateau0.25..2. Raw embedding decoder has discovery typo R10=100% vs original55.56%.

## Forward pass9 (planned)
Exact edit: best_combined142 plus 0.5D atlayer8. Layers4/8/12 one-shot prototype calibration fit142 (ridge0.1,strength0.75); layers16/20/24/28 half output transport. READOUT both all218. Outer76 not used to choose this addition.

Numerical correction: stable blockwise float64-sum cosine of effective heads is0.618395 (initial full-tensor torch norm reduction gave an inaccurate0.7213); embedding checkpoint cosine=0.909052. Grams/maps used matrix products, unaffected.

Pass9 combined+embedding: all218 macro R10=79.9, R1=60.7; item-paired +53.4±3.0pp. Reserved76 full: {1: {'macro_gain': np.float64(6.43), 'macro_SE': np.float64(4.07), 'item_gain': np.float64(5.15), 'item_SE': np.float64(1.86), 'improved': 12, 'worsened': 1}, 10: {'macro_gain': np.float64(25.61), 'macro_SE': np.float64(6.62), 'item_gain': np.float64(19.63), 'item_SE': np.float64(3.74), 'improved': 28, 'worsened': 0}}. Embedding increment: {1: {'macro_gain': np.float64(4.0), 'macro_SE': np.float64(4.0), 'item_gain': np.float64(1.32), 'item_SE': np.float64(1.32), 'improved': 1, 'worsened': 0}, 10: {'macro_gain': np.float64(4.42), 'macro_SE': np.float64(4.01), 'item_gain': np.float64(1.97), 'item_SE': np.float64(1.39), 'improved': 3, 'worsened': 0}}.

## Forward pass10 (planned)
VALIDATION74 unchanged pass9 edit: calibration142 on4/8/12, +0.5D embedding decoder on8, half head transport on16/20/24/28.

Pass10 validation embed142: macro R10=50.4 vs36.6, R1=26.0 vs22.5; item-paired +20.6±3.6pp. Saved best_embed142/. Embedding incremental validation gain is only0.2 macro pp.
- inner late calibration(16,),a=0.1: R10=43.21,R1=23.69
- inner late calibration(16,),a=0.25: R10=43.57,R1=22.02
- inner late calibration(16,),a=0.5: R10=44.40,R1=22.02
- inner late calibration(16,),a=0.75: R10=44.76,R1=22.02
- inner late calibration(16, 20),a=0.1: R10=44.52,R1=23.69
- inner late calibration(16, 20),a=0.25: R10=45.36,R1=22.38
- inner late calibration(16, 20),a=0.5: R10=46.19,R1=22.38
- inner late calibration(16, 20),a=0.75: R10=47.38,R1=22.02
- inner late calibration(16, 20, 24),a=0.1: R10=44.52,R1=24.05
- inner late calibration(16, 20, 24),a=0.25: R10=45.83,R1=22.74
- inner late calibration(16, 20, 24),a=0.5: R10=47.02,R1=22.38
- inner late calibration(16, 20, 24),a=0.75: R10=47.38,R1=21.67
- inner late calibration(28,),a=0.1: R10=43.69,R1=22.02
- inner late calibration(28,),a=0.25: R10=45.83,R1=22.38
- inner late calibration(28,),a=0.5: R10=47.02,R1=24.05
- inner late calibration(28,),a=0.75: R10=46.90,R1=23.69

Cross-fitting on discovery142 in4 task-stratified folds (seed9032) to check late-layer changes without in-sample recall. Each fold map uses only other discovery examples; ridge0.1, same prototypes.
- OOF late(16,),a=0.25: R10=46.47,R1=18.58
- OOF late(16,),a=0.5: R10=46.93,R1=18.48
- OOF late(16,),a=0.75: R10=45.90,R1=17.94
- OOF late(16, 20),a=0.25: R10=50.05,R1=20.53
- OOF late(16, 20),a=0.5: R10=49.38,R1=20.24
- OOF late(16, 20),a=0.75: R10=46.43,R1=19.60
- OOF late(16, 20, 24),a=0.25: R10=50.91,R1=20.50
- OOF late(16, 20, 24),a=0.5: R10=48.66,R1=19.28
- OOF late(16, 20, 24),a=0.75: R10=45.00,R1=18.99
- OOF late(28,),a=0.25: R10=50.96,R1=19.42
- OOF late(28,),a=0.5: R10=51.22,R1=19.60
- OOF late(28,),a=0.75: R10=49.64,R1=19.28
- OOF late(16, 20, 28),a=0.25: R10=52.32,R1=21.64
- OOF late(16, 20, 28),a=0.5: R10=51.93,R1=21.18
- OOF late(16, 20, 28),a=0.75: R10=47.40,R1=19.82
- OOF late(16, 20, 24, 28),a=0.25: R10=52.54,R1=20.64
- OOF late(16, 20, 24, 28),a=0.5: R10=50.32,R1=18.64
- OOF late(16, 20, 24, 28),a=0.75: R10=44.07,R1=17.17

Selected conservative late correction at16/20/28, strength0.25: discovery cross-fit macro R10=52.32 vs46.07, R1=21.64 vs17.61. Higher strengths lose association hits. Layer24 left head-transport-only to retain an independent readout.

## Forward pass11 (planned)
Exact edit: pass9 architecture (calibration142 on4/8/12, +0.5D on8, half-head transport on16/20/24/28), plus one-shot prototype ridge updates at16/20/28 fit to142 discovery examples relative to half-head baseline, ridge0.1, strength0.25. READOUT both all218; reserved76 not used to choose late correction.

Pass11 late-calibration142: all218 macro R10=82.0,R1=66.2; item-paired +56.4±3.0pp. Reserved76 full: {1: {'macro_gain': np.float64(14.02), 'macro_SE': np.float64(5.22), 'item_gain': np.float64(11.95), 'item_SE': np.float64(3.27), 'improved': 23, 'worsened': 1}, 10: {'macro_gain': np.float64(31.37), 'macro_SE': np.float64(6.74), 'item_gain': np.float64(27.96), 'item_SE': np.float64(4.33), 'improved': 34, 'worsened': 0}}. Late increment reserved76: {1: {'macro_gain': np.float64(7.59), 'macro_SE': np.float64(4.38), 'item_gain': np.float64(6.8), 'item_SE': np.float64(2.85), 'improved': 14, 'worsened': 1}, 10: {'macro_gain': np.float64(5.75), 'macro_SE': np.float64(1.93), 'item_gain': np.float64(8.33), 'item_SE': np.float64(2.84), 'improved': 10, 'worsened': 0}}.

## Forward pass12 (planned)
VALIDATION74 exact unchanged pass11 edit: calibration142 (ridge0.1) strength0.75 on4/8/12, embedding+0.5D on8, half-head transport on16/20/24/28 and late prototype correction strength0.25 on16/20/28.

Pass12 late142 validation: macro R10=53.6 vs36.6,R1=30.9 vs22.5; item-paired +25.3±4.1pp. Saved best_late142/; current best.
Testing label-free earlier-state transport as a causal control for semantic prototype calibration.

Label-free state transport control underperforms semantic prototype calibration (inner R10~34 vs43). Testing one-shot residual/sample preconditioning with discovery cross-fitting only.
- normalizedFalse,channelpower0.0,ridge0.1: OOF R10=52.32,R1=21.64
- normalizedTrue,channelpower0.0,ridge0.01: OOF R10=48.28,R1=21.90
- normalizedTrue,channelpower0.0,ridge0.1: OOF R10=52.54,R1=21.75
- normalizedTrue,channelpower0.0,ridge1.0: OOF R10=52.38,R1=20.42
- normalizedFalse,channelpower0.5,ridge0.1: OOF R10=51.88,R1=22.00
- normalizedTrue,channelpower0.5,ridge0.01: OOF R10=50.78,R1=22.11
- normalizedTrue,channelpower0.5,ridge0.1: OOF R10=52.43,R1=21.86
- normalizedTrue,channelpower0.5,ridge1.0: OOF R10=49.91,R1=20.74
- normalizedFalse,channelpower1.0,ridge0.1: OOF R10=51.38,R1=22.11
- normalizedTrue,channelpower1.0,ridge0.01: OOF R10=52.89,R1=22.22
- normalizedTrue,channelpower1.0,ridge0.1: OOF R10=52.93,R1=21.86
- normalizedTrue,channelpower1.0,ridge1.0: OOF R10=49.34,R1=21.24

Preconditioning controls show no material cross-fitted gain (best52.93 vs52.32); retaining simpler unnormalized ridge geometry.

## Forward pass13 (planned)
Causal weight-only control: lens.J.8=D_embedding, all other matrices original. D derived from early head/embedding weights by closed-form dictionary alignment, with only a rank-irrelevant global normalization determined from discovery residuals. No labeled calibration and no output head transport. READOUT both all218. Current best remains saved best_late142/.

Pass13 weight-only embedding layer8: all218 macro R10=34.0 vs24.0, R1=18.3 vs11.2; item-paired +3.2±1.2pp,7 improved0 worsened; typo R10=100% vs50%,R1=57.1% vs21.4%. Reserved76: {1: {'macro_gain': np.float64(4.0), 'macro_SE': np.float64(4.0), 'item_gain': np.float64(1.32), 'item_SE': np.float64(1.32), 'improved': 1, 'worsened': 0}, 10: {'macro_gain': np.float64(12.0), 'macro_SE': np.float64(4.9), 'item_gain': np.float64(3.95), 'item_SE': np.float64(2.25), 'improved': 3, 'worsened': 0}}.

## Forward pass14 (planned)
VALIDATION74 with weight-only embedding decoder at8, other layers original. No labeled calibration; causal validation of lexical-geometry mechanism. Best combined saved best_late142/.

Pass14 embedding-only validation: R10=36.6,R1=22.5 unchanged; paired0±0pp. Thus lexical decoder's standalone practice improvement did not generalize to this validation set.

## Forward pass15 (planned)
VALIDATION74, best_late142 minus embedding term: early4/8/12 J+0.75 ridge-update (fit142,ridge0.1), late16/20/28 C_half J+0.25 ridge-update, 24 C_half J. Other tensors original. Tests removing unsupported component while retaining established semantic/head repair.

Pass15 no-embedding validation: macro R10=53.4,R1=30.9; item-paired +25.0±4.1pp. Embedding increment0.2 macro pp is unsupported; simpler version saved best_simple142/.
Fixed architecture four-fold all218 cross-fit: {1: {'macro': np.float64(21.200604665317087), 'per_task': {'association': 0.0, 'multihop': 36.07, 'multilingual': 37.98, 'poetry': 3.39, 'typo': 28.57}}, 10: {'macro': np.float64(50.71580730096985), 'per_task': {'association': 21.43, 'multihop': 82.51, 'multilingual': 71.43, 'poetry': 6.78, 'typo': 71.43}}}, paired{1: {'macro_gain': np.float64(10.0), 'macro_SE': np.float64(1.77), 'item_gain': np.float64(13.57), 'item_SE': np.float64(1.73), 'improved': 62, 'worsened': 0}, 10: {'macro_gain': np.float64(26.7), 'macro_SE': np.float64(3.56), 'item_gain': np.float64(29.74), 'item_SE': np.float64(2.61), 'improved': 101, 'worsened': 0}}.

## Forward pass16 (planned)
Refit same fixed simple architecture on all218 practice examples: early4/8/12 strength0.75, late16/20/28 strength0.25 relative to C_half J, ridge0.1, centered early-head unit candidate prototypes, layer24 C_half J, no embedding term. READOUT both all218 (in-fit audit only; cross-fit and validation judge generalization).

Pass16 all218 refit official in-fit audit: macro R10=97.3,R1=88.8; item-paired +71.7±2.6pp. This is not an unbiased generalization estimate; fixed-architecture cross-fit R10=50.72,R1=21.20, paired +29.74±2.61pp R10 with0 losses is the relevant practice check.

## Forward pass17 (planned)
VALIDATION74 exact unchanged all218 refit, fixed architecture: J'=J+0.75 ridge at4/8/12; C_half J+0.25 ridge at16/20/28; C_half J at24; ridge0.1, unit centered early-head prototypes, no embedding term. Only practice examples fitted.

Pass17 simple218 validation: macro R10=55.2 vs36.6,R1=31.7 vs22.5; item-paired +27.7±4.3pp. Saved best_simple218/; current best confirmed candidate.

Multi-target diagnosis: multilingual items have3-4 intermediates; centered-head prototype pairwise cosine median0.036, so averaging dilutes individual tokens. Testing fixed layer-specific emphasis in closed-form calibration, not prompt routing or experts; original discovery142 cross-fit only.
- role position strength0.25: OOF R10=46.99,R1=18.82
- role position strength0.5: OOF R10=47.57,R1=19.62
- role position strength0.75: OOF R10=47.57,R1=19.62
- role position strength1.0: OOF R10=47.57,R1=19.91
- role hardest strength0.25: OOF R10=46.67,R1=18.17
- role hardest strength0.5: OOF R10=47.68,R1=18.75
- role hardest strength0.75: OOF R10=47.79,R1=19.22
- role hardest strength1.0: OOF R10=47.57,R1=19.33

Selected role correction: fixed blend0.5 of average prototype and indexed intermediate at4(first),8(second),12(third),16(fourth; clamp to last if fewer). Single fixed matrix/layer, no item routing. Discovery OOF R10=47.57 vs45.54, multilingual67.57 vs58.70; broad plateau0.5..1.0. Strength0.5 frozen before reserved evaluation.

## Forward pass18 (planned)
Role142: fit142 only,ridge0.1,early update0.75 at4/8/12; late update0.25 at16/20/28; half-head output transport at16/20/24/28; no embedding term. Targets role-emphasized at4/8/12/16, average prototype elsewhere. READOUT both all218; reserved76 compare against simple142, not in-fit performance.

Pass18 role142 official all218: macro R10=81.8,R1=70.6; item-paired +58.0±2.9pp. Unfitted reserved76 full: {1: {'macro_gain': np.float64(12.04), 'macro_SE': np.float64(4.45), 'item_gain': np.float64(13.82), 'item_SE': np.float64(3.49), 'improved': 23, 'worsened': 1}, 10: {'macro_gain': np.float64(28.89), 'macro_SE': np.float64(6.79), 'item_gain': np.float64(29.06), 'item_SE': np.float64(4.5), 'improved': 33, 'worsened': 0}}. Role increment vs simple142: {1: {'macro_gain': np.float64(2.22), 'macro_SE': np.float64(0.69), 'item_gain': np.float64(3.51), 'item_SE': np.float64(1.22), 'improved': 9, 'worsened': 0}, 10: {'macro_gain': np.float64(1.74), 'macro_SE': np.float64(0.67), 'item_gain': np.float64(2.74), 'item_SE': np.float64(1.14), 'improved': 6, 'worsened': 0}}.

## Forward pass19 (planned)
VALIDATION74 exact unchanged role142 edit from pass18: targets blend0.5 mean and position-specific intermediate at4/8/12/16, mean targets at20/28, fit142,ridge0.1,early0.75,late0.25,half-head transport late, no embedding term.

Pass19 role142 validation: macro R10=54.7 vs36.6,R1=33.8 vs22.5; item-paired +27.0±4.2pp. Versus same-fit simple142: +1.3 macro R10,+2.9 macro R1. Role modification supported by reserved76 and validation; saved role142_confirmed/.
Role218 fixed-architecture cross-fit: {1: {'macro': np.float64(23.457044946347526), 'per_task': {'association': 0.0, 'multihop': 37.7, 'multilingual': 47.62, 'poetry': 3.39, 'typo': 28.57}}, 10: {'macro': np.float64(51.78723587239842), 'per_task': {'association': 21.43, 'multihop': 82.51, 'multilingual': 76.79, 'poetry': 6.78, 'typo': 71.43}}}; paired{1: {'macro_gain': np.float64(12.25), 'macro_SE': np.float64(1.86), 'item_gain': np.float64(17.13), 'item_SE': np.float64(2.05), 'improved': 67, 'worsened': 0}, 10: {'macro_gain': np.float64(27.78), 'macro_SE': np.float64(3.56), 'item_gain': np.float64(31.46), 'item_SE': np.float64(2.63), 'improved': 105, 'worsened': 0}}.

## Forward pass20 (planned)
Role218 refit: exact same role142 structure and strengths, all218 practice examples used in one-shot solves. J+0.75 update at4/8/12; C_half J+0.25 update at16/20/28; C_half J at24. Targets blend0.5 mean/position at4/8/12/16, mean at20/28, ridge0.1, no embedding. READOUT both all218 for save/scoring audit; cross-fit and validation measure generalization.

Pass20 role218 official in-fit audit: macro R10=98.0,R1=96.8; item-paired +72.8±2.5pp. Do not interpret in-fit metrics as generalization; fixed-architecture cross-fit gives macro R10=51.79 vs24.01, R1=23.46 vs11.20; paired item R10+31.46±2.63pp,R1+17.13±2.05pp.

## Forward pass21 (planned)
VALIDATION74 exact unchanged role218 from pass20: early0.75 correction on4/8/12, late0.25 correction on16/20/28 relative to C_half J, C_half J on24, ridge0.1 fitall218, roleblend0.5 at4/8/12/16, average targets20/28, no embedding term.

Pass21 role218 validation: macro R10=56.1 vs36.6,R1=34.2 vs22.5; item-paired +29.1±4.3pp. Saved best_role218/; best confirmed.
No-head-transport cross-fit ablation: {1: {'macro': np.float64(23.409425898728482), 'per_task': {'association': 0.0, 'multihop': 37.7, 'multilingual': 47.38, 'poetry': 3.39, 'typo': 28.57}}, 10: {'macro': np.float64(46.67346749758531), 'per_task': {'association': 7.14, 'multihop': 79.23, 'multilingual': 77.62, 'poetry': 5.08, 'typo': 64.29}}}.

## Forward pass22 (planned)
Causal no-head-transport ablation: same role218 targets, fit218,ridge0.1,early0.75 at4/8/12,late0.25 at16/20/28, but all correction baselines original J rather than C_half J; 24 is original. No embedding term. READOUT both all218; best saved best_role218/.

Pass22 no-head ablation in-fit audit: macro R10=98.2,R1=96.2. Near-perfect in-fit recall does not distinguish mechanisms: cross-fitted R10 drops51.79->46.67 without head transport.

## Forward pass23 (planned)
VALIDATION74 unchanged no-head-transport ablation from pass22: role218 target correction with ridge0.1,early0.75 at4/8/12,late0.25 at16/20/28; all baselines original J,24 original,no embedding term. Compare with pass21 confirmed full role218. Best full candidate saved best_role218/.

Pass23 no-head ablation validation: macro R10=56.3,R1=31.8; item-paired +29.4±4.3pp. Slightly higher R10 but lower R1 than full role218 (56.1/34.2,+29.1±4.3pp); tiny R10 difference not decisive. Saved best_nohead218/.
- Cross-fitted fixed-matrix blend t=0.0: R10=46.67,R1=23.41.
- Cross-fitted fixed-matrix blend t=0.25: R10=48.10,R1=23.41.
- Cross-fitted fixed-matrix blend t=0.5: R10=47.94,R1=23.48.
- Cross-fitted fixed-matrix blend t=0.75: R10=48.60,R1=23.30.
- Cross-fitted fixed-matrix blend t=1.0: R10=51.79,R1=23.46.

## Forward pass24 (planned)
Fixed symmetric blend0.5 between full role218 and no-head role218: early4/8/12 unchanged; late16/20/28 average the two independently derived calibrated matrices; 24=(0.75 I+0.25 C_out)J24. Equivalent quarter-strength checkpoint-head transport plus corresponding averaged ridge corrections. All prototypes fit practice218 only, ridge0.1,early0.75,late0.25,role-emphasis0.5,no embedding term. READOUT both all218, then validation unchanged. No prompt-specific routing.

Pass24 fixed half-blend in-fit audit: macro R10=98.1,R1=96.6; item-paired +72.9±2.5pp. Saved blend218_candidate/.
No-head cross-fit paired: {1: {'macro_gain': np.float64(12.21), 'macro_SE': np.float64(1.86), 'item_gain': np.float64(17.05), 'item_SE': np.float64(2.04), 'improved': 68, 'worsened': 0}, 10: {'macro_gain': np.float64(22.66), 'macro_SE': np.float64(2.83), 'item_gain': np.float64(28.98), 'item_SE': np.float64(2.56), 'improved': 98, 'worsened': 0}}.
Half-blend cross-fit paired: {1: {'macro_gain': np.float64(12.28), 'macro_SE': np.float64(1.86), 'item_gain': np.float64(17.16), 'item_SE': np.float64(2.04), 'improved': 68, 'worsened': 0}, 10: {'macro_gain': np.float64(23.92), 'macro_SE': np.float64(3.07), 'item_gain': np.float64(29.17), 'item_SE': np.float64(2.55), 'improved': 100, 'worsened': 0}}.

## Forward pass25 (planned; final)
VALIDATION74 unchanged fixed half-blend from pass24. Exact edit: half full-role218 + half no-head-role218 matrices, early layers identical, late16/20/28 blended calibrated maps,24 quarter-strength output-coordinate transport. All calibration practice218 only, ridge0.1,early0.75,late0.25,role-emphasis0.5,no embedding term. After result choose saved candidate with largest confirmed paired validation R10 gain; no further fitting or search.
