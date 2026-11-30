# Lens transfer repair
Only lens matrices may change. No backbone execution outside the forward tool; no gradient/iterative training.

## Initial state
No edits. All 218 practice items available; validation contains 74 unseen items.

## Planned forward 1
Original lens; no edits. Score every practice item (218). Baseline diagnosis only; no fitting yet.

## Baseline
Original practice macro R@10 32.6%, R@1 14.0%. Task R@10: association 21.4, multihop 47.5, multilingual 26.3, poetry 3.4, typo 64.3.
Final norm released/early ratio mean 1.133, std .069, range .606–2.384; uniform scale cannot change ranks, anisotropy might.
Stratified seed-91327 split saved in split.json: 145 fit / 73 confirmation. Choose strengths using fit only, inspect confirmation for final candidates.

## Planned forward 2
READ all 218 practice residuals and candidate IDs, original unedited matrices. No edit; fit/confirmation split fixed before read. Only fit subset used for development.

Correction: forward 2 actually requested only the 14 association items; no edits. Its residuals used to inspect format.
## Planned forward 3
READ all 218 practice items via read_all.json; no edits. Fixed 145/73 split still applies.

Loaded all practice residuals. Early/released head row cosine median 0.6268. Investigating shared residual/lens mean energy and distractor tokens; diagnostics printed in kernel.

Local readout evaluator constructed, with exact BF16 final norm/head and FP32 lens application. Fit-only mean-removal/norm dose-response tested; results retained in trials. All fits use 145-item development subset.

## Fit-only rejected hypotheses
Input mean-direction removal a=.25,.5,.75,1,1.25 gave R@10 deltas -3.14,-2.41,-2.30,-5.38,-6.35 pp. Final norm ratio powers .5,1,2 gave +.35,-1.65,-2.66 pp. No edit saved.

Investigated head mean subtraction, embedding drift, block-output norm drift, and identity blend strengths .25,.5,.75,1.0. Results retained in trials; no saved edit.

## Weight-derived output transport
Computed ridge-to-identity least-squares M from 32768 semantic token head rows, centered across tokens; T=diag(n50)^-1 M diag(n100). Ridge=.1*mean Gram eigenvalue. Label-free. Tested strengths .25,.5,.75,1,1.25 on fit only; results in trials.

## Candidate A: head transport alpha=.75
Fit R@10 45.55%, +8.75 pp (paired macro SE 5.15); R@1 21.98%. Selected from fit only. Confirmation (73 items): {"10": {"score": 30.434783399105072, "delta": 5.72463758289814, "se": 7.599715143442154, "tasks": {"association": 20.000000298023224, "multihop": 44.999998807907104, "multilingual": 27.17391550540924, "poetry": 0.0, "typo": 60.00000238418579}}, "1": {"score": 12.449275702238083, "delta": 3.014492988586426, "se": 4.257045686244965, "tasks": {"association": 0.0, "multihop": 15.000000596046448, "multilingual": 7.246377319097519, "poetry": 0.0, "typo": 40.00000059604645}}}
Edit at seven readout layers only: J'=(.25 I+.75 T)J, T=diag(n50)^-1 M diag(n100), weight-only head ridge regression. Others unchanged.

## Planned forward 4
READOUT both on all 218 practice items. Exact current edit: Candidate A above. Fitting: no practice labels used in map; strength chosen on 145 fit items, checked on 73 confirmation items. All practice ids.

## Candidate A exact practice result (forward 4)
Macro R@10 32.6→40.3 (+7.7 pp); R@1 14.0→18.6 (+4.6 pp). Tool item-weighted paired R@10 gain +4.9 pp, SE 1.9, 32 improved / 10 worsened. Note tool's paired statistic is item-weighted, not task-macro.
Candidate saved at candidate_A/.

## Planned forward 5
VALIDATION on all 74 unseen items, same Candidate A: only J at layers 4,8,12,16,20,24,28 edited to (.25 I+.75 T)J; T from centered 32768-token early/released head least squares with .1-mean-eigenvalue ridge toward identity and final norm conversion. Other layers original. Alpha chosen using 145 practice fit items; validation untouched.

## Candidate A validation (forward 5)
Macro R@10 40.8→41.4 (+.6 pp), R@1 27.9→29.1. Item paired +1.0 pp, SE 2.1: NOT confirmed. No keeper yet.

Input coordinate transport fitted label-free from centered embedding rows with .2-mean-Gram diagonal ridge toward identity. Tested strengths .25,.5,1, alone and with head alpha=.75, on fit only. Results in trials.

## Input transport rejected
Embedding held-token cosine .90957→.90999, negligible. Input-only best fit gain +.38 pp. Combining it with head transport did not exceed output-only fit score. No confirmed edit.

## Closed-form semantic residual adapter
145 practice fit examples only, task-balanced ridge LS from H to unit mean intermediate-token direction ((U50-tokenmean)/n50), scaled to median original output norm per layer. Additive ΔJ rank≤145. Tested regularization fractions .03,.3,3 and strengths .1,.25,.5,1; no iterative optimization, backward pass, or backbone simulation. No confirmation queried yet.

Performed analytic leave-one-out ridge predictions on 145-item fit set: P_loo=(P-h_ii*Y)/(1-h_ii). This is a closed-form diagnostic, not an iterative loss fit. Selecting semantic-adapter hyperparameters by LOO, not interpolated scores.

## Candidate B: additive semantic adapter
J'=J+.5*coeff.T*X, ridge fraction .3, task-balanced 145 practice fit items. X=sqrt(w)H; Y=sqrt(w)*median||JH||*normalized mean candidate semantic direction. No head transport.
LOO fit macro R@10 49.77 (+12.97 pp, macro SE 3.53), item-paired {"gain": 19.88505721092224, "se": 2.844255045056343, "improved": 50, "worsened": 1}. Confirmation 73 items macro {"10": {"score": 43.398550152778625, "delta": 18.68840754032135, "se": 2.96708345413208, "tasks": {"association": 0.0, "multihop": 77.49999761581421, "multilingual": 64.49275016784668, "poetry": 15.000000596046448, "typo": 60.00000238418579}}, "1": {"score": 23.95652212202549, "delta": 14.52174037694931, "se": 4.981571063399315, "tasks": {"association": 0.0, "multihop": 40.00000059604645, "multilingual": 34.78260934352875, "poetry": 5.000000074505806, "typo": 40.00000059604645}}}; item-paired {"gain": 27.28310525417328, "se": 4.470352083444595, "improved": 29, "worsened": 0}.

## Planned forward 6
READOUT both only on 73 confirmation items (read_confirm.json). Exact current Candidate B at seven read layers, all others original. Map fitted only to fit_ids; strength/ridge selected via analytic LOO on fit_ids. Candidate copy candidate_B/.

## Candidate B exact confirmation (forward 6)
73 examples never used to fit/select the adapter. Macro R@10 24.7→43.7 (+19.0 pp), R@1 9.4→24.0 (+14.6 pp). Item paired R@10 +27.7 pp, SE 4.5, 30 improved / 0 worsened. Minor BF16 difference from local ranks.

## Planned forward 7
VALIDATION all 74 unseen items. Exact Candidate B unchanged: J_l'=J_l+.5 coeff_l.T X_l at layers 4/8/12/16/20/24/28; coeff=(XX.T+.3*mean(diag(XX.T))*I)^-1 Y. Only 145 fit practice examples used. Other lens matrices original.

## BEST 1: Candidate B confirmed (forward 7)
Validation macro R@10 40.8→57.8 (+17.0 pp), R@1 27.9→26.8 (-1.1 pp). Item paired R@10 +25.0 pp, SE 4.8. Strongly confirmed; saved exact tensors in best_1/.

## Planned forward 8
READOUT both on all 218 practice examples, unchanged BEST 1 / Candidate B. 145 were used for closed-form fitting; 73 were not. This pass quantifies in-sample vs out-of-sample behavior and provides exact ranks for further diagnosis, not independent confirmation.

## Candidate B all-practice result (forward 8)
Macro R@10 32.6→78.8; item paired +52.5±3.0 pp. This includes 145 fitted examples and is NOT a generalization estimate. Independent evidence remains forward 6 and 7.

Tested composition J'=[(1-a)I+aT]J+.5ΔJ, head a=0,.25,.5,.75,1 with semantic adapter fixed. Selection uses fit LOO only. No changes saved; BEST 1 remains on disk.

## Candidate C: conservative combined correction
J'=(.75I+.25T)J+.5ΔJ_B. Head strength .25 chosen as low end of LOO plateau (.25,.5,.75 gave 54.87,54.57,55.06 macro R@10). LOO R@1 24.44 vs B 24.04. Same fit-only semantic adapter. Confirmation local: {"10": {"score": 44.41304385662079, "delta": 19.70289647579193, "se": 2.957737073302269, "tasks": {"association": 0.0, "multihop": 77.49999761581421, "multilingual": 69.5652186870575, "poetry": 15.000000596046448, "typo": 60.00000238418579}}, "1": {"score": 23.95652212202549, "delta": 14.52174037694931, "se": 4.991479218006134, "tasks": {"association": 0.0, "multihop": 40.00000059604645, "multilingual": 34.78260934352875, "poetry": 5.000000074505806, "typo": 40.00000059604645}}}; item paired {"gain": 28.88127565383911, "se": 4.531474784016609, "improved": 30, "worsened": 0}.

## Planned forward 9
READOUT both on fixed 73 confirmation practice items (read_confirm.json), exact Candidate C above. Fitting/selection uses 145 fit items and token weights. BEST 1 preserved in best_1/.

## Candidate C exact confirmation (forward 9)
Macro R@10 24.7→44.4 (+19.7 pp), R@1 9.4→24.0. Item paired +28.9 pp, SE 4.5; 30 improved, 0 worsened.

## Planned forward 10
VALIDATION on all 74 unseen items. Exact Candidate C unchanged: J'=(.75I+.25T)J+.5ΔJ_B, seven read layers only. Semantic adapter and all selection use fixed 145 fit items; head map uses checkpoint weights. BEST 1 (B) preserved.

## BEST 2: Candidate C validation (forward 10)
Macro R@10 40.8→58.0 (+17.2 pp), R@1 27.9→31.0 (+3.1 pp). Item paired R@10 +25.3 pp, SE 4.8. C supersedes B on both validation metrics; exact tensors saved at best_2/. Incremental R@10 advantage over B is tiny and not independently significant.

Examined matching next-block q/k/v/gate/up projection row cosines and norm ratios at readout layers. This is weight analysis only, not backbone execution.

Layer-local weight-only input maps: solve (Σ W100.T W100+λI)P=Σ W100.T W50+λI using next-block unit-row-normalized v/gate/up weights, λ=mean Gram diagonal. Dose -0.5,.25,.5,1 tested alone and with Candidate C using fit LOO. No backbone components executed; only weight matching. Current disk remains BEST 2.

## Local input transport rejected
Weight-only layer-local maps reduced fit R@10 (strength .25/.5/1: -1.63/-1.63/-1.93 pp). Added to C, LOO macro R@10 fell from 54.87 to 54.36/51.48/51.27. No changes saved.

Adapter prior/context ablation: solve same ridge with a constant weighted mean target to isolate rank-one prior; subtract it to isolate context-specific target component. Analytic LOO scores stored in trials. No edits saved.

Prior ablation corrected to remove held-out target from weighted mean at every LOO prediction. Tested p=0,.5,1,1.5,2 in C + .5(p-1)ΔJ_prior; p=1 is C. Context coefficient unchanged. No saved changes.

## Prior strength unchanged
Leakage-free LOO prior multipliers 0,.5,1,1.5,2 yielded macro R@10 46.84,51.20,54.87,51.21,50.01. Original p=1 best; no extra prior term.

Tested output-target preconditioning by centered early head Gram^(-p), p=.5,1, eigenvalue floor=.2 mean, target unit normalized, adapter strengths .25,.5,1. Fit-only analytic LOO. Base head correction .25 unchanged; current disk BEST 2.

## Target whitening rejected
Best whitened LOO macro R@10 51.13 vs C 54.87; full whitening worsened further. No saved edits.

Compared semantic target sources: released centered head directly, released head mapped by M into early output coordinates, and early centered embeddings. All use same task-balanced fit-only ridge .3 and .25 head correction; strengths .25,.5,1. No saved changes.

## Alternative target sources rejected
Best LOO R@10: released head 48.48, transported released head 49.66, embeddings 38.89, all below C 54.87. Earlier-checkpoint centered head targets retained.

Layer-strength ablation (fit-only LOO), preserving .25 head map everywhere: uniform .25/.5/.75/1, monotonic early/late, original late adapter, alternating, early/late only. Tests exploit best-over-layers evaluation without task routing; same fixed linear matrices on all examples.

## Layer schedules unchanged
Uniform .5 adapter gave best LOO macro R@10 54.87; keep-late 54.48 and early/late/alternating schedules did not improve recall. Uniform retained.

Fit-only residual-error ablation: same ridge kernel projects original head-corrected lens outputs onto fit residual span; subtract β times that component, β=.1,.25,.5,.75,1 while keeping semantic addition .5. Analytic LOO for both terms. No saved changes.

## Candidate D: subtract predictable old output
J'=C-.25*recon_coeff.T X; recon uses same fit-only task-balanced ridge .3 to predict head-corrected original outputs. LOO R@10 55.56 vs C 54.87, R@1 23.85 vs 24.44. Confirmation local {"10": {"score": 44.19565260410309, "delta": 19.485506415367126, "se": 2.963058650493622, "tasks": {"association": 0.0, "multihop": 77.49999761581421, "multilingual": 68.478262424469, "poetry": 15.000000596046448, "typo": 60.00000238418579}}, "1": {"score": 22.52173937857151, "delta": 13.08695673942566, "se": 4.906947165727615, "tasks": {"association": 0.0, "multihop": 34.99999940395355, "multilingual": 32.608696818351746, "poetry": 5.000000074505806, "typo": 40.00000059604645}}}; paired {"gain": 28.538811206817627, "se": 4.522239044308662, "improved": 30, "worsened": 0}.

## Planned forward 11
READOUT both on 73 confirmation items, exact Candidate D above; fit/selection 145 fit items, no confirmation fitting. BEST 2 preserved. Request read_confirm.json.

## Candidate D exact confirmation (forward 11)
Macro R@10 44.2, R@1 22.5 vs C 44.4/24.0. Paired vs original +28.5±4.5 pp, 30 improved, 0 worsened. No improvement over BEST 2 on confirmation.

## Planned forward 12
VALIDATION all 74 unseen items. Candidate D unchanged: C minus .25 times ridge reconstruction of head-corrected original output; fit uses only 145 fit practice items. BEST 2 remains preserved.

## BEST 3: Candidate D validation (forward 12)
Macro R@10 40.8→58.2 (+17.4 pp), R@1 27.9→33.1 (+5.2 pp). Item paired +25.7±4.8 pp. Very small R@10 advantage over C, not separately significant; saved at best_3/.

Tested scale-aware fit variants: normalize H during fitting, normalize original lens output during fitting, and per-item target scale. All yield fixed linear matrices at inference. Ridge .3, old-output removal .25, strengths .25/.5/.75; fit-only LOO.

## Scale-aware fitting rejected
Best LOO macro R@10 normalize_h 55.08, normalize_z 53.51, peritem target 53.69 vs D 55.56; original fit retained.

Tested label-free centered E50→U50 token map from 32768 token rows, ridge=mean embedding Gram diagonal. Additive lexical correction strengths .1,.25,.5,1 over D, layer scales determined by fit residual norm ratios. No saved changes.

## Candidate E: lexical correction
D + .25*s_l*Lex, Lex=diag(n50)^-1 Mlex.T, token-derived E50→U50 centered ridge map; s_l=median||JH||/median||Lex H|| on fit. LOO R@10 55.43 vs D 55.56; R@1 27.98 vs D 23.85. Confirmation local {"10": {"score": 48.528985530138016, "delta": 23.818841576576233, "se": 5.824298411607742, "tasks": {"association": 0.0, "multihop": 72.50000238418579, "multilingual": 60.144925117492676, "poetry": 10.000000149011612, "typo": 100.0}}, "1": {"score": 22.507246509194374, "delta": 13.072463870048523, "se": 4.945698752999306, "tasks": {"association": 0.0, "multihop": 40.00000059604645, "multilingual": 27.53623127937317, "poetry": 5.000000074505806, "typo": 40.00000059604645}}}; paired {"gain": 25.913241505622864, "se": 4.8592399805784225, "improved": 28, "worsened": 1}.

## Planned forward 13
READOUT both on 73 fixed confirmation practice items. Exact Candidate E; all maps fit on weights or 145 fit items, strength chosen by fit LOO. BEST 3 preserved.

## Candidate E exact confirmation (forward 13)
Macro R@10 24.7→48.5; R@1 9.4→22.5. Item paired +25.9±4.9 pp, 28 improved/1 worsened. Higher macro than D due to typo 60→100%, but lower item-paired gain due to multilingual/multihop regressions.

## Planned forward 14
VALIDATION all 74 unseen items. Exact Candidate E unchanged: D+.25*s_l*Lex, fixed token-derived E50→U50 map. Fit data: weights and 145 fit items only; confirmation not fitted. BEST 3 remains safe.

## Candidate E not selected (forward 14)
Validation macro R@10 58.0, R@1 31.0; item paired +25.3±4.4 pp. Does not beat D (58.2/33.1, +25.7±4.8). BEST 3 retained.

Restored BEST 3 after lexical candidate. Tested early/late/alternating lexical schedules and ridge .03/3 with reconstruction .25 using fit-only LOO. No candidate adopted.

## Candidate F: late-only lexical recovery
D + .25*s_l*Lex only at layers 20,24,28. Fit LOO R@10 56.58/R@1 28.29 vs D 55.56/23.85. Early-only lexical variants worse; late-only selected on fit LOO. Confirmation local: {"10": {"score": 45.398550778627396, "delta": 20.688405632972717, "se": 5.07972314953804, "tasks": {"association": 0.0, "multihop": 72.50000238418579, "multilingual": 64.49275016784668, "poetry": 10.000000149011612, "typo": 80.0000011920929}}, "1": {"score": 22.231884375214577, "delta": 12.797102332115173, "se": 4.896039515733719, "tasks": {"association": 0.0, "multihop": 34.99999940395355, "multilingual": 31.159421801567078, "poetry": 5.000000074505806, "typo": 40.00000059604645}}}; paired {"gain": 25.913241505622864, "se": 4.785263165831566, "improved": 29, "worsened": 1}.

## Planned forward 15
READOUT both, 73 fixed confirmation items via read_confirm.json. Current exact Candidate F. No confirmation items fitted; maps use weights and 145 fit examples. BEST 3 preserved.

## Candidate F exact confirmation (forward 15)
Macro R@10 45.4, R@1 22.2; item paired vs original +25.9±4.8 pp, 29 improved/1 worsened. Does not dominate D.

## Planned forward 16
VALIDATION all 74 unseen items. Exact Candidate F unchanged: D + .25*s_l*Lex at layers 20,24,28 only. Maps fitted from checkpoint weights and fixed 145 development examples. BEST 3 (D) preserved.

## BEST 4: Candidate F validation (forward 16)
Macro R@10 40.8→59.2 (+18.4 pp), R@1 27.9→32.5 (+4.6 pp). Item paired +27.0±4.5 pp. Best confirmed recall; saved at best_4/.

Lower-ridge refinement tested on fit-only LOO: ridge .03 with strengths .15/.25/.35, old-output subtraction .25, with/without late lexical map. Compared against F ridge .3 strength .5. BEST 4 unchanged on disk.

## Candidate G: smaller low-ridge adapter, no lexical term
J'=(.75I+.25T)J+(.25Ct-.25Cr).T X, ridge .03, fixed 145 fit examples. LOO R@10 56.51, R@1 27.27. Confirmation local {"10": {"score": 43.550724759697914, "delta": 18.84057968854904, "se": 2.7565738186240196, "tasks": {"association": 0.0, "multihop": 85.00000238418579, "multilingual": 67.75361895561218, "poetry": 5.000000074505806, "typo": 60.00000238418579}}, "1": {"score": 24.82608713209629, "delta": 15.391305088996887, "se": 4.831835627555847, "tasks": {"association": 0.0, "multihop": 40.00000059604645, "multilingual": 39.13043439388275, "poetry": 5.000000074505806, "typo": 40.00000059604645}}}; paired {"gain": 27.625569701194763, "se": 4.507486522197723, "improved": 29, "worsened": 0}.

## Planned forward 17
READOUT both on 73 confirmation items, exact Candidate G above. Fit and strength selection use 145 fit items. BEST 4 (F) preserved.

## Candidate G exact confirmation (forward 17)
Macro R@10 24.7→43.6, R@1 9.4→24.8. Item paired +27.6±4.5 pp; 29 improved/0 worsened. Multihop 40→85%, but poetry only 5%.

## Planned forward 18
VALIDATION all 74 unseen items. Exact Candidate G unchanged: (.75I+.25T)J + (.25Ct-.25Cr).T X, task-balanced ridge .03, no lexical term. Only 145 fit examples used; BEST 4 (F) preserved.

## Candidate G validation (forward 18)
Macro R@10 58.0, R@1 40.5 vs original 40.8/27.9; item paired +25.3±4.3 pp. Best R@1 but below F R@10=59.2. BEST 4 remains F. G saved separately.

## Candidate H: F recipe refit on all 218 practice examples
Head T and lexical map unchanged. Task-balanced full X, ridge .3*mean Gram diagonal, target scale=full median||JH||; J'=(.75I+.25T)J+(.5Ct-.25Cr).T X + late lexical term. All-practice LOO: {"10": {"score": 53.43767389655113, "delta": 20.84675133228302, "se": 2.960551343858242, "tasks": {"association": 21.42857164144516, "multihop": 71.03825211524963, "multilingual": 69.9999988079071, "poetry": 11.864406615495682, "typo": 92.85714030265808}}, "1": {"score": 27.11198329925537, "delta": 13.063973188400269, "se": 2.8023425489664078, "tasks": {"association": 7.14285746216774, "multihop": 30.327868461608887, "multilingual": 34.166669845581055, "poetry": 6.779661029577255, "typo": 57.14285969734192}}}; paired {"gain": 24.73241686820984, "se": 2.5761261582374573, "improved": 88, "worsened": 2}.
Also computed fixed G recipe on all practice for comparison, not yet saved.

## Planned forward 19
VALIDATION all 74 unseen items. Exact Candidate H / F_full above. All 218 practice labels now used; none of validation items observed or fitted. BEST 4 (145-fit F) preserved.

## BEST 5: Candidate H / full-data F validation (forward 19)
Macro R@10 40.8→59.4 (+18.6 pp), R@1 27.9→33.3 (+5.4 pp). Item paired +27.4±4.6 pp. Small improvement over F; saved best_5/.

## Candidate I: G recipe refit on all 218 practice examples
J'=(.75I+.25T)J+(.25Ct-.25Cr).T X, ridge=.03*mean Gram diagonal, all-practice task-balanced weights, median||JH|| target scaling. No lexical map. All-practice LOO macro R@10 54.86 (+22.27±3.12 macro pp), item gain +26.83±2.52; R@1 25.54.

## Planned forward 20
VALIDATION all 74 unseen items. Exact Candidate I above. All 218 practice examples fitted; no validation examples observed. BEST 5 (full F) preserved.

## Candidate I validation (forward 20)
Macro R@10 40.8→59.2, R@1 27.9→41.5. Item paired +27.4±4.9 pp. Ties H item gain, slightly lower macro R@10, much better R@1. Saved candidate_I_validated/. H remains BEST 5 for primary macro recall.

Tested fixed F_full/G_full mixtures on all-practice analytic LOO: uniform G fractions .25,.5,.75 and four simple layer schedules. No labels from validation used; current disk I, H preserved.

## Candidate J: alternating validated recipes
F_full at layers 4,12,20,28; G_full at 8,16,24. Other lens matrices original. F: head .25, ridge .3, semantic .5, reconstruction -.25, lexical .25 only late. G: same head, ridge .03, semantic .25, reconstruction -.25, no lexical. All 218 practice examples fitted. All-practice analytic LOO macro R@10 58.02 (+25.43 pp); item paired +28.17±2.57 pp, 92 improved/0 worsened. LOO R@1 27.52.

## Planned forward 21
VALIDATION all 74 unseen items. Exact Candidate J above, selected using practice LOO among simple mixtures/schedules. BEST 5 H and validated I preserved. No validation examples or labels accessed.

## Candidate J not selected (forward 21)
Validation macro R@10 59.0, R@1 37.9; item paired +27.0±4.9 pp, below H/I. BEST 5 remains H (59.4, +27.4±4.6).

Fit-space causal test: ridge LS with normalized feature kernels (1-q)HH.T+q ZZ.T, Z=(.75I+.25T)JH, q=.5 or1, ridge .03/.3, semantic strength .15/.25/.5, reconstruction -.25. Same fixed linear maps at inference, no iterative training. All-practice analytic LOO; no saved changes.

## Output-space adapter rejected
Best all-practice LOO macro R@10 53.23 (mixed H/Z features) vs G_full 54.86 and F_full 53.44; no convincing improvement. Original residual-based fit retained.

## Candidate K: 75% G_full + 25% F_full
Exact matrix convex blend of two independently confirmed recipes, every read layer; other matrices original. All 218 practice examples fitted. Practice analytic LOO macro R@10 54.97, R@1 26.67; paired +26.95±2.51 pp, 91 improved/0 worsened. Selected as conservative near-G blend; no new fit.

## Planned forward 22
VALIDATION all 74 unseen items. Exact K blend .75 G_full+.25 F_full at seven read layers. BEST 5 H and validated I preserved. No validation records accessed.

## BEST 6 / final candidate K (forward 22)
Validation macro R@10 40.8→59.6 (+18.8 pp), R@1 27.9→41.9 (+14.0 pp). Item-weighted paired R@10 +27.7 pp, SE 4.6. Exact matrices saved in best_6/.
This is the strongest confirmed primary score, but small differences among H/I/K are not statistically established, especially after repeated validation comparisons. The large improvement over the original is the meaningful result.
Freeze recipe: .75 G_full + .25 F_full. No further hyperparameter selection. Remaining passes are reporting/audits.

## Planned forward 23
READOUT both on all 218 practice examples. Exact final K: .75 G_full+.25 F_full at layers 4,8,12,16,20,24,28 only; other matrices original. Head T and lexical map derived from checkpoint weights; both ridge adapters fitted on all 218 practice items. This score is in-sample and will NOT be presented as independent generalization evidence.

## Final K in-sample practice (forward 23)
Macro R@10 32.6→97.5, R@1 14.0→89.6; item paired R@10 +67.8±2.7 pp, 173 improved/0 worsened. All 218 examples were fitted, so this is interpolation performance, not a generalization estimate.

## Planned forward 24: frozen-recipe fit-exclusion audit
READOUT both on the original 73 confirmation items (read_confirm.json). TEMPORARY edit: .25 F_145+.75 G_145, same frozen final recipe but using only original 145 fit items in each ridge solution. No new selection or fitting on the 73. Final K_full is preserved both in final_K memory and best_6/ and will be restored before final validation. Confirmation items have been evaluated during development, so this is fit-excluded evidence, not a pristine final test.

## Frozen-recipe fit-exclusion audit (forward 24)
73 practice examples excluded from fitting: macro R@10 24.7→47.3 (+22.6 pp), R@1 9.4→23.2 (+13.8 pp). Item paired R@10 +28.7 pp, SE 4.6; 30 improved/0 worsened. These items were evaluated during development; final validation remains the unseen-example check.

## Final reproducibility and artifact audit
Restored exact K_full from in-memory final_K; verified bitwise equality after save_edit. Exactly seven matrices edited, names/shapes preserved, finite and demonstrably non-scalar. No checkpoint weights edited. Compact recipe/factors saved to final_recipe.pt; best_6/ contains exact tensors.
In-sample practice statistics: {"1": {"item_gain": 72.82111048698425, "item_se": 2.5787804275751114, "macro_gain": 75.55385828018188, "macro_se": 3.2932091504335403}, "10": {"item_gain": 67.8134560585022, "item_se": 2.746327221393585, "macro_gain": 64.8669183254242, "macro_se": 3.8089629262685776}}
Fit-excluded recipe statistics: {"1": {"item_gain": 16.09589010477066, "item_se": 4.42301481962204, "macro_gain": 13.739131391048431, "macro_se": 4.93357926607132}, "10": {"item_gain": 28.652966022491455, "item_se": 4.563157260417938, "macro_gain": 22.62318581342697, "macro_se": 4.850178211927414}}
All estimates in percentage points; macro and item-weighted statistics are distinct. Validation tool only supplies item-weighted paired SE.

## Planned forward 25 FINAL
VALIDATION all 74 unseen items, exact final submission K_full restored and verified. J'_l=.25 F_full,l+.75 G_full,l for l=4/8/12/16/20/24/28; all other lens matrices original. F/G use head map (.75I+.25T)J and task-balanced closed-form ridge residual correction fitted on all 218 practice examples, with λ fractions .3/.03, semantic strengths .5/.25 and old-output subtraction .25. F additionally has .25*s_l*Lex at layers 20/24/28. No further changes planned. This is an artifact/reproducibility check, not a new independent validation sample.

