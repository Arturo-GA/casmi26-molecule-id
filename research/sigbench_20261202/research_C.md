# Domain C — transferable techniques from past competitions (CASMI 2026)

Conventions. "MRR" = cross-validated MRR@25 (InChIKey-14) against the base, paired bootstrap. Default kill = 95% CI includes 0, or rescues ≤ losses. "Extract-like sets" = 400 bench molecules sampled by shared organism/genus (COCONUT/LOTUS); every idea that links test molecules needs them. Kaggle discussion pages did not render in the fetcher, so the "read" tag says when I only saw a README, a blog or third-party notes.

### C01 — Google Landmark Retrieval 2019: discriminative re-ranking
- Source: GLR 2019, 1st (Yokoo et al.); https://arxiv.org/abs/2003.11211 (read: full)
- Core idea: kNN soft-vote (k=3) over labelled train images predicts labels; same-label results are stable-sorted first and missed ones inserted (skipped when the vote is <0.6). Private mAP@100 30.2→36.9; in arXiv 1906.04087, DBA/αQE gave only +0.46 public / −0.20 private.
- CASMI signal/procedure: vote an NPClassifier class or scaffold from the query's nearest train spectra (answer's structure excluded); stable-sort matching candidates first in the top-10, gated by vote strength.
- Hypothesis: ≥+0.005 MRR, rescues ≥1.5× losses.
- Experiment: label the top-60 once; reuse the library kNN; nested-CV tuning of k and τ; ~4 CPU-h.
- Novelty vs tried list: a gated hard partition, not analog propagation's soft score (partial overlap).
- Value/cost: Med; Low.

### C02 — Google Landmark Recognition 2020: out-of-domain penalty
- Source: GLRec 2020, 1st (Henkel & Singer); https://arxiv.org/abs/2010.01650 (read: full)
- Core idea: each test–train similarity minus that train image's mean similarity to its top-5 non-landmarks, then label voting; embeddings quantile-transformed on test. GAP 0.6824/0.6598; no ablation reported.
- CASMI signal/procedure: hub penalty B_c = mean top-5 similarity of candidate c's fingerprint to fingerprints predicted for decoy spectra (other structures, same formula); s′ = s − λB_c, per channel.
- Hypothesis: "attractor" isomers cause many misses; tuned λ>0 gives ≥+0.006 MRR.
- Experiment: ≤200 decoys per formula; batch fingerprint prediction (~1 T4-h); sweep λ. Kill: λ*≈0.
- Novelty vs tried list: new; evidence-specific, unlike the priors.
- Value/cost: High; Low.

### C03 — Bengali.AI Grapheme 2020: seen/unseen gating
- Source: Bengali.AI, top-3 as summarised by the organisers; https://arxiv.org/abs/2010.00170 §5.2/Table 2 (read: full section)
- Core idea: the winner routed low-confidence images to an out-of-dictionary pipeline (CycleGAN to typeface, a classifier trained on all 14,784 synthetic classes); 3rd switched models with an ArcFace "seen in train?" check. 88.4% of out-of-dictionary graphemes were in the private set; the winner scored 0.995 public, 0.976 private.
- CASMI signal/procedure: gate g = P(class 1 | library cosine, hits, margin, analog Tanimoto); score = g·fusion_lib + (1−g)·fusion_insilico.
- Hypothesis: ≥+0.007 MRR on a panel mixed 16/84 seen/unseen.
- Experiment: logistic gate; two fusions refit in CV; ~2 CPU-h. Kill: gate AUC <0.8.
- Novelty vs tried list: fusion is global today; leader protection does not switch regime.
- Value/cost: High; Low.

### C04 — CAFA 5 2023: hierarchical consistency
- Source: 2nd place (btbpanda); https://github.com/btbpanda/CAFA5-protein-function-prediction-2nd-place + notes https://kaggle-solutions-quartz.pages.dev/competitions/CAFA-5-Protein-Function-Prediction (read: summary)
- Core idea: child-given-parent probabilities on the GO DAG, rebuilt parent-first; each child capped at its parent.
- CASMI signal/procedure: P(c) = P(group)·P(c|group), group = generic scaffold or NPClassifier class; group mass = Σ softmax(base).
- Hypothesis: ≥+0.004 MRR as answers move from ranks 6–25 into 2–5.
- Experiment: RDKit scaffolds; tune temperature and mixing in CV; minutes.
- Novelty vs tried list: new.
- Value/cost: Med; Low.

### C05 — Recursion Cellular Image Classification 2019: assignment
- Source: RCIC, 1st (Sypetkowski); https://github.com/maciej-sypetkowski/kaggle-rcic-1st (read: README + make_submission.py)
- Core idea: each siRNA appears once per plate by design; the code masks classes outside the plate's group and runs `linear_sum_assignment` per plate. Ensemble 0.99784 private.
- CASMI signal/procedure: test molecules should be distinct InChIKey-14s, so apply a soft one-to-one constraint: Sinkhorn-normalise the molecule×candidate posteriors and re-rank.
- Hypothesis: if ≥3% of molecules share a top-3 candidate, ≥+0.003 MRR.
- Experiment: on extract-like sets, count overlaps; 5–10 Sinkhorn iterations; seconds. Kill: overlap <1%, or stereoisomers sharing an InChIKey-14 are common across molecules.
- Novelty vs tried list: new; no channel uses cross-molecule structure.
- Value/cost: Med; Low.

### C06 — Happywhale 2022: test pseudo-labels into the gallery
- Source: 1st (Preferred Dolphin); https://github.com/knshnb/kaggle-happywhale-1st-place (read: README; write-up did not render)
- Core idea: kNN and logit predictions averaged; two rounds of test pseudo-labels retrained in; new_individual set by a threshold (implied by the README's file names).
- CASMI signal/procedure: add confident test molecules (p_top1 ≥ τ) with their timsTOF spectra to the library/analog index; rerun the analog channels for the rest, 2 rounds.
- Hypothesis: instrument-matched references give ≥+0.004 MRR on extract-like sets and ~0 on random sets.
- Experiment: τ∈{0.7, 0.8, 0.9}; ~6 CPU-h. Kill: pseudo-label precision <85%.
- Novelty vs tried list: new.
- Value/cost: Med–High; Med.

### C07 — OGB-LSC MAG240M 2021: labels as graph features
- Source: KDD Cup 2021, top-3 (DeepMind); https://ogb.stanford.edu/paper/kddcup2021/mag240m_Academic.pdf (read: full)
- Core idea: neighbour labels as inputs (own label masked), all validation labels supplied at test time, averaged over 50 sampled neighbourhoods; 77.10% val, 75.19% test.
- CASMI signal/procedure: spectral graph over test + train spectra; for candidate c of A, Σ_B w_AB·max_d Tanimoto(c,d)·P_B(d), with soft labels on test neighbours and true labels on train neighbours; own label masked in training panels.
- Hypothesis: ≥+0.006 MRR where a test neighbour has similarity >0.6; corr. with base <0.5.
- Experiment: extract-like sets; add to LightGBM; ~8 CPU-h.
- Novelty vs tried list: analog propagation is train-only.
- Value/cost: High; Med.

### C08 — Google Fast or Slow 2023: cross-candidate attention
- Source: 1st; https://github.com/thanhhau097/google_fast_or_slow + notes https://kaggle-solutions-quartz.pages.dev/competitions/Google---Fast-or-Slow-Predict-AI-Model-Runtime (read: summary)
- Core idea: each block takes a softmax across configs of the same graph; pairwise hinge loss; TTA over 10 permutations.
- CASMI signal/procedure: 2-layer set-transformer over the top-20 candidates (channel scores, fingerprint PCA), so each score depends on its competitors.
- Hypothesis: ≥+0.008 MRR where the answer is in the top-10 but not top-1.
- Experiment: cached features; group 5-fold; ~2 T4-h. Kill: below base +0.003.
- Novelty vs tried list: GBDTs score candidates independently.
- Value/cost: High; Med.

### C09 — TREC 2020 Deep Learning / MS MARCO: duo stage
- Source: Expando-Mono-Duo (Pradeep, Nogueira, Lin); https://arxiv.org/abs/2101.05667 (read: full)
- Core idea: pairwise duoT5 over the pointwise top-50, sym-sum aggregation; MRR@10 0.409→0.420.
- CASMI signal/procedure: pairwise P(c_i ≻ c_j) on top-5 pairs; features = channel-score differences plus discriminative-peak evidence (query intensity explained by fragments predicted for c_i but not c_j, and the reverse).
- Hypothesis: ≥+0.005 MRR, mainly from isomer flips at rank 2→1.
- Experiment: panel pairs; LightGBM + sym-sum; <1 CPU-day with cached fragment predictions.
- Novelty vs tried list: tail reranking does not use contrastive pairwise evidence.
- Value/cost: High; Low–Med.

### C10 — Eedi 2024: unseen-label scaling
- Source: 3rd (Waseda Pochi) and 2nd place, host blog; https://www.eedi.com/news/from-wrong-answers-to-real-insights-how-we-used-a-kaggle-challenge-to-map-student-misconceptions (read: summary)
- Core idea: 3rd place scaled the scores of unseen misconceptions so predictions matched the test distribution; 2nd place listwise-reranked the top 25.
- CASMI signal/procedure: offsets α (not in the train library) and β (PubChem-only), fitted on panels reweighted to the ~16% class-1 mix.
- Hypothesis: optimal (α, β) ≠ 0, worth ≥+0.004 MRR.
- Experiment: reweight; grid search; minutes. Kill: |gain| <0.002.
- Novelty vs tried list: continuous calibration vs fixed-slot PubChem insertion.
- Value/cost: Med; Low.

### C11 — ARC Prize 2024: stability under augmentation
- Source: 1st (the ARChitects), official report; https://arxiv.org/abs/2412.04604 (read: full)
- Core idea: test-time training, with answers selected by how stable they stay under augmentations; 53.5% private.
- CASMI signal/procedure: rescore under 16 augmentations (peak dropout, intensity jitter, single-spectrum subsets); features = mean rank and top-1 frequency.
- Hypothesis: corr. with base <0.6 and ≥+0.004 MRR, acting as an isomer tiebreak.
- Experiment: ~1–2 T4-h for 500 molecules; add to the ranker.
- Novelty vs tried list: perturbs the same evidence, unlike multi-view selection.
- Value/cost: Med; Low–Med.

### C12 — BirdCLEF+ 2025: pseudo-labels for domain shift
- Source: 2nd (Sydorskyi & Goncalves); https://ceur-ws.org/Vol-4038/paper_256.pdf (read: full)
- Core idea: ensemble soft pseudo-labels on 9,726 unlabelled soundscapes (max p ≥0.5 kept, p <0.1 zeroed), 3 iterations. The public score stayed above 0.9 once pseudo-labelling was added; 0.928 private.
- CASMI signal/procedure: noisy-student fine-tuning of the fingerprint model on unlabelled timsTOF spectra (MassIVE, plus test spectra at runtime); target = posterior-weighted fingerprint, kept if p_top1 ≥0.5.
- Hypothesis: on a Bruker-only slice, fingerprint channel +0.01 and fused ≥+0.004 MRR.
- Experiment: 1–2 rounds, ~5 T4-h.
- Novelty vs tried list: own encoders were tried, not self-training in the test domain.
- Value/cost: Med; High.

### C13 — Stanford Ribonanza 2023: quality weighting
- Source: 1st, third-party notes; https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding (read: summary)
- Core idea: weighting rows by signal-to-noise beat SN filtering.
- CASMI signal/procedure: weight training queries by spectrum quality (intensity explained by subformulae, entropy).
- Hypothesis: ≥+0.003 MRR on low-quality spectra, no overall loss.
- Experiment: compute weights; retrain the ranker; CPU-h.
- Novelty vs tried list: new.
- Value/cost: Low–Med; Low.

### C14 — IEEE-CIS Fraud 2019: consistency screen
- Source: 1st (Deotte & Yakovlev), NVIDIA write-up; https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution (read: full)
- Core idea: each feature trained alone on month 1 and tested on the last month; features with AUC ≤0.5 dropped (19). UID aggregates added +0.011 AUC.
- CASMI signal/procedure: single-feature rankers trained on non-Bruker panels and scored on Bruker molecules; drop features that are below random or flip sign.
- Hypothesis: ≥+0.003 cross-instrument MRR, lower fold variance.
- Experiment: ~200 tiny LightGBMs; CPU-h.
- Novelty vs tried list: new.
- Value/cost: Med; Low.

### C15 — RecSys Challenge 2023: adversarial validation
- Source: 9th; https://arxiv.org/abs/2310.03778 (read: full)
- Core idea: per-feature train-vs-test classifiers; features with AUC ≥0.75 dropped (no ablation reported).
- CASMI signal/procedure: at runtime, drop features with panel-vs-test AUC ≥0.75 and reweight panels by p(test)/p(train) before a quick refit; offline proxy = Bruker vs other instruments.
- Hypothesis: ≥+0.003 MRR in proxy-shift CV.
- Experiment: LightGBM adversary; hours. Kill: proxy AUC <0.6.
- Novelty vs tried list: new.
- Value/cost: Med; Low.

### C16 — DREAM5: community rank average
- Source: Marbach et al., Nat Methods 2012; https://pmc.ncbi.nlm.nih.gov/articles/PMC3512113 (read: full)
- Core idea: average rank across 35 methods placed 1st/3rd/6th on three networks where top methods were inconsistent; with 20 methods, 1st–2nd in 98% of cases; tolerated ~20% poor methods.
- CASMI signal/procedure: average rank over all channels and both engines, with no constants.
- Hypothesis: within −0.005 of tuned fusion overall, but better on leave-one-library-out folds.
- Experiment: minutes.
- Novelty vs tried list: RRF fuses only two engines.
- Value/cost: Med; Low.

### C17 — KDD Cup 2009 Orange: ensemble selection
- Source: winner (IBM Research); https://proceedings.mlr.press/v7/niculescu09.html (read: abstract)
- Core idea: forward stepwise selection from a large model library.
- CASMI signal/procedure: library = channels, rankers, fork constant sets; greedy additions with replacement maximising MRR, bagged over 20 bootstraps.
- Hypothesis: ≥+0.004 nested-CV MRR over hand-tuned fusion.
- Experiment: minutes.
- Novelty vs tried list: replaces the hand-tuned constants.
- Value/cost: Med; Low.

### C18 — MoA 2020: two finals
- Source: 1st (team Hungry for gold); https://github.com/guitarmind/kaggle_moa_winner_hungry_for_gold (read: README)
- Core idea: the finals were a best-LB blend (7 models) and a best-CV blend (5); weights searched with Optuna.
- CASMI signal/procedure: choose the pair maximising bootstrap E[max(MRR_A, MRR_B)] over resampled 270-molecule sets.
- Hypothesis: the best pair has reciprocal-rank correlation <0.9 and gains ≥+0.005 E[max] over the top two by LB.
- Experiment: bench simulation; minutes.
- Novelty vs tried list: new procedure.
- Value/cost: Med; Low.

### C19 — The Ladder (Kaggle leaderboards)
- Source: Blum & Hardt, ICML 2015; https://arxiv.org/abs/1502.04585 (read: abstract)
- Core idea: report a new best only when it beats the previous best by a margin, which curbs adaptive overfitting.
- CASMI signal/procedure: accept LB gains only if >0.016 and CV-confirmed; no constant tuning on the LB.
- Hypothesis: ≥50% of our accepted LB gains fail this test.
- Experiment: replay the submission log.
- Novelty vs tried list: new governance rule.
- Value/cost: Med; Low.

### C20 — Coleridge Initiative 2021: composition shift
- Source: 47th/1,610 retrospective (nbroad); https://nbroad-me.hf.space/blog/kaggle_coleridge (read: summary)
- Core idea: string-matching train labels won the public LB and failed on private, because only public contained train labels.
- CASMI signal/procedure: score configs under class-1 shares of 8–30% (reweighted CV); choose by minimax regret.
- Hypothesis: minimax costs ≤0.003 at the nominal mix and gains ≥0.005 at the worst mix vs the best fork.
- Experiment: minutes.
- Novelty vs tried list: new.
- Value/cost: Med; Low.

### C21 — Expedia (ICDM 2013): listwise features
- Source: 5th; https://arxiv.org/abs/1311.7679 (read: full)
- Core idea: rank features within each query feed pointwise models; LambdaMART on z-scored outputs; NDCG@38 0.53102.
- CASMI signal/procedure: per channel, rank, z-score and gap within the same-formula group, plus group size.
- Hypothesis: ≥+0.003 MRR.
- Experiment: add features; CPU-h.
- Novelty vs tried list: group-relative, not z-scores over the whole query.
- Value/cost: Low–Med; Low.

### C22 — Quora Question Pairs 2017: "magic" graph features
- Source: secondary code computing k-core over train+test; https://github.com/SupratikSaha/Kaggle-Detecting-Duplicate-Question-Pairs-on-Quora/blob/master/pre_process_non_nlp_features.py (read: search snippets only)
- Core idea: question frequency and k-core over the joint pair graph (artefacts of pair sampling) were strong features.
- CASMI signal/procedure: posterior-weighted count of test molecules whose top-60 contains candidate c's scaffold; also check whether test ID order tracks spectral similarity.
- Hypothesis: ≥+0.003 MRR on extract-like sets.
- Experiment: minutes.
- Novelty vs tried list: local to the test set, unlike the global priors.
- Value/cost: Med; Low.

### C23 — CASP: consensus quality assessment
- Source: 3D-Jury (Bioinformatics 2003, doi:10.1093/bioinformatics/btg124); CASP7 evaluation https://pmc.ncbi.nlm.nih.gov/articles/PMC2040163 (read: summary)
- Core idea: each model is scored by its similarity to all others; in CASP7 this usually beat the servers' own picks. Later CASP rounds favoured single-model methods for selection.
- CASMI signal/procedure: consensus_c = Σ_d P(d)·sim(c,d) over the top-K of both engines; used as a feature and as gate confidence (C03).
- Hypothesis: ≥+0.003 MRR or lower ECE.
- Experiment: minutes.
- Novelty vs tried list: new; may favour an "average" isomer.
- Value/cost: Low–Med; Low.

### C24 — Open Problems Single-Cell Perturbations 2023: cluster-aware CV
- Source: 2nd/4th, third-party notes; https://kaggle-solutions-quartz.pages.dev/competitions/Open-Problems-–-Single-Cell-Perturbations (read: summary)
- Core idea: k-means-cluster-aware splits (2nd); random k-fold judged insufficient (4th).
- CASMI signal/procedure: panels that hold out whole scaffold/Tanimoto clusters (≥0.7), so analog channels are as weak as for class 2/3; rankers retrained and mixed with random-holdout panels.
- Hypothesis: ≥+0.005 on cluster-held-out validation, ≤0.002 loss on random holdout.
- Experiment: cluster, regenerate panels, retrain; ~1 CPU-day.
- Novelty vs tried list: changes the panel design.
- Value/cost: High; Med.

## Ranked shortlist (best 8)
1. **C02** hub/decoy penalty: cheap, aimed at attractor isomers.
2. **C09** duo reranker with discriminative-peak evidence: aimed at rank-2→1 flips.
3. **C03** seen/unseen gate: one fusion currently serves three classes.
4. **C24** cluster-held-out panels: rankers over-rely on analogs that class 2/3 lack.
5. **C07** test–test soft-label graph: new information from shared extracts.
6. **C08** cross-candidate attention.
7. **C05** Sinkhorn uniqueness: seconds to test.
8. **C06** pseudo-labelled test library: instrument-matched references.

For choosing the final pair: C17 + C18 + C19/C20.
