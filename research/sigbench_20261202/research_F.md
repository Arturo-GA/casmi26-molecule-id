# F. New ideas of the 3-Dec-2026 round (transfer from library neighbours)

Added after the A–E triage, once the bench showed that errors stay inside the true formula (R76) and that the
analog's structure alone does not separate the truth from a wrong top-1 (feasibility check of 3-Dec). Both ideas
move spectral evidence from library compounds that resemble each *candidate* (not the query) onto that candidate.

### F01 — MetFusion-style neighbour spectral transfer (K01)
- Source: MetFusion: integration of compound identification strategies; Gerlich & Neumann; J Mass Spectrom 2013; https://doi.org/10.1002/jms.3123 (read: abstract-level summary via web search)
- Core idea: re-scores in-silico candidate lists (MetFrag) with the spectral similarity between the query and library (MassBank) spectra of compounds structurally similar to each candidate. On 1062 spectra the reported rank of the correct compound improved from 28 to 7, even when the correct compound was absent from the library.
- CASMI signal: kn_w4(c) = Σ_j tan(c,n_j)^4 · s(q,n_j) / Σ_j tan(c,n_j)^4 over the 10 library structures n_j closest to candidate c (Morgan r2 2048, tan ≥ 0.2, ±200 Da), excluding c itself and the query identity group. s = maximum hybrid shifted entropy similarity between the query (merged per polarity) and up to 3 spectra of n_j (shift = candidate mass − neighbour mass).
- Hypothesis: among same-formula isomers the neighbours of the true structure have spectra closer to the query: ΔMRR CI > 0 on P and one F panel, robust to removing near-duplicates (tan ≥ 0.95) and same-mass neighbours.
- Experiment: CPU on sigbench (ISO, ISO+r, TOP); controls for library proximity (kn_ntan, kn_n5, residual), near-duplicates (x95, x90), duplicate deposits and isomers (xs90, xiso), Enveda siblings (xP), source bias (train-only subset) and a within-candidate shuffle null. Deployable variant: a rank layer over the 0.520 notebook with the same-mass exclusion (xiso).
- Novelty: candidate-centric analog evidence; independent of fragment-rule scoring and of the query-centric analog channel of the public base.
- Value/cost: High if it survives xiso; CPU ~35 min for the bench.

### F02 — ModiFinder-style fragment conservation transfer (K02)
- Source: ModiFinder: Tandem Mass Spectral Alignment Enables Structural Modification Site Localization; Zare Shahneh et al.; J Am Soc Mass Spectrom 2024; https://doi.org/10.1021/jasms.4c00061 (read: abstract-level summary via web search; preprint https://doi.org/10.1101/2024.02.17.580849)
- Core idea: aligns the MS/MS of a known compound with that of an unknown analog. Shifted and unshifted peaks show which substructures contain the modification and give a per-atom site likelihood (adapted from PTM site localisation in proteomics).
- CASMI signal: top-3 K01 neighbours of each candidate; peaks of the best neighbour spectrum are annotated with in-silico fragment keys (single acyclic cuts, two-bond ring cuts, ion ±H). A peak is conserved for candidate c when c yields the same key. Conserved peaks should appear unshifted in the query and the others shifted: k2_score = agreement − contradiction; k2_cons = conserved share; k2_xiso = k2_score without same-mass neighbours.
- Hypothesis: adds to K01 on same-formula isomers: ΔMRR CI > 0 on top of the ISO+r+K01 base.
- Experiment: CPU on sigbench (ISO, ISO+r) and stacked on the ISO+r+K01 base.
- Novelty: uses which neighbour peaks each candidate conserves, i.e. where candidates actually differ.
- Value/cost: Medium; CPU ~30 min.

### F03 — Joint learning of the partial signals as ranker features (LambdaMART stacking)
- Source: From RankNet to LambdaRank to LambdaMART: An Overview; Burges; Microsoft Research Technical Report MSR-TR-2010-82, 2010; https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/ (not re-read in this session; standard learning-to-rank reference)
- Core idea: gradient-boosted trees trained with LambdaRank gradients learn non-linear combinations and interactions of many weak ranking features.
- CASMI signal: the partial bench signals (bt_llr, bt_nb, btml_nb, fr_llr, fr_prec1; K01 kn_w4, kn_max, kx_xiso) as extra features of the casmi LightGBM lambdarank base, instead of a fixed z-blend.
- Hypothesis: signals that are partial alone add up and interact with the engine features: P and one F with CI > 0, ALL ≥ +0.010 and P ≥ +0.015.
- Experiment: bundles fixed in advance (BUN1–BUN4), null controls (within-query permutation, Gaussian noise, re-seeded base), four seed pairs, deployable forms (stage-2 on a ranked list; TOP-view top-30 re-ranker with and without library features).
- Result (3-Dec): strong in the primary isomer view (BUN2: P ≈ +0.035, ALL ≈ +0.0125 over four seed pairs; nulls ≤ +0.006 on P). Lost as a stage-2 on a fixed list; small but positive inside a top-30 re-ranker without library features (ALL +0.003 to +0.004).
- Result in the 0.520's cell-36 form (isomer layer over the top 25, 3-Dec): an isomer ranker with the bundle fails without a gate, with a per-query library gate and with the continuous base score, because it demotes class-1 answers. Keeping the group's library leader in place (margin ≥ 0.05) passes the pre-registered rule: test-class mix on P +0.0213 [+0.0008, +0.0412] over the base without library features, +0.0002 over the base with them, P class 1 still −0.033. This is an indication to confirm, not an independent test, because the margin distributions on P were inspected first. Group ablation: K01, BT and FR all contribute.
- Library-aware isomer ranker (3-Dec, Enmiendas 16-17): adding the engine's library features to the isomer ranker does not create a gain over the library-aware base (test-class mix on P +0.0007 [-0.0038, +0.0066]). Over the base without library features it gives +0.053, mostly from the library rule itself. The configuration with the best worst case over both bases on F (lam 2, gap 0.05) replicates with two new seed pairs: +0.001 (library base) and +0.057* (base without library). This is the configuration built for the 0.520, locally only (submissions/isolayer_0520).
