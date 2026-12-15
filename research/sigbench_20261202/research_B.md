# Research B — proteomics, other spectroscopies, spectrum-search engineering

Notation: AUCsf = same-formula pairwise AUC; ΔMRR = CV gain of base⊕signal (paired bootstrap); ρ = within-molecule Spearman with base; Pred = cached ICEBERG/GLACIER spectra of the top-60. Default kill: AUCsf < 0.55, ΔMRR CI includes 0, or ρ > 0.8.

### B01 — Percolator transductive rescoring
- Source: Semi-supervised learning for peptide identification from shotgun proteomics datasets; Käll et al.; Nat Methods 2007; https://doi.org/10.1038/nmeth1113 (read: abstract only)
- Core idea: a per-dataset classifier iteratively separates confident targets from decoys; 17–77% more identified spectra.
- CASMI signal: ranker weights adapted to the test set. Decoys are the top-1 of a panel scored against a same-formula train spectrum whose molecule is absent from that panel.
- Hypothesis: with labels hidden, ΔMRR ≥ +0.004.
- Experiment: mokapot (linear, then GBDT) on base features, 3 iterations; CPU <1 h. Kill: ΔMRR < +0.002.
- Novelty: adapting on unlabelled test data not tried.
- Value/cost: Med; Low.

### B02 — PeptideProphet ΔCn gating
- Source: Empirical statistical model to estimate the accuracy of peptide identifications made by MS/MS and database search; Keller et al.; Anal Chem 2002; https://peptideprophet.sourceforge.net/pep-proph.pdf (read: abstract only)
- Core idea: LDA of XCorr′, ΔCn (best–second gap) and ln SpRank, then an EM mixture per dataset to get posteriors.
- CASMI signal: per-component gaps ΔCn_k and an EM posterior P(top-1 correct) as query-level interaction features, so priors gain weight when evidence is flat.
- Hypothesis: ΔMRR ≥ +0.003, mostly in the low-confidence tercile.
- Experiment: 2-Gaussian EM on the base margin; LightGBM; CPU minutes. Kill: ΔMRR < +0.002.
- Novelty: confidence gating not tried.
- Value/cost: Med; Low.

### B03 — Decoy-query hubness z-score (passatutto)
- Source: Significance estimation for large scale metabolomics annotations by spectral matching; Scheubert et al.; Nat Commun 2017; https://www.nature.com/articles/s41467-017-01318-5 (read: abstract only)
- Core idea: target–decoy FDR across 70 datasets. Tuning per project added 139% annotations and no universal threshold held, so scores need context-specific nulls.
- CASMI signal: z(c,q) = (s(c,q) − mean_d s(c,d))/sd_d over 50 decoy train spectra of the same formula. This demotes "hub" candidates that score well everywhere.
- Hypothesis: +0.02 AUCsf for z-scored FPNet and forward scores; ΔMRR ≥ +0.005.
- Experiment: matrix products and Pred cosines against the decoys; CPU <2 h. Kill: gain < 0.01.
- Novelty: a per-candidate null has not been tried.
- Value/cost: High; Low.

### B04 — XCorr offset background
- Source: A fast SEQUEST cross correlation algorithm; Eng et al.; J Proteome Res 2008; https://doi.org/10.1021/pr800420s (read: abstract only; Comet docs: https://uwpr.github.io/Comet/parameters/parameters_202601/xcorr_processing_offset.html)
- Core idea: XCorr subtracts the mean dot product over ±75 offsets from the zero-offset dot product, removing chance matches.
- CASMI signal: XC(c) = E_c(0) − mean_δ E_c(δ), where E_c(δ) is the intensity explained by c's fragments shifted by δ ∈ ±{3…40} Da.
- Hypothesis: +0.02 AUCsf over raw explained intensity, mostly for large fragment sets.
- Experiment: reuse the MetFrag-like fragments; CPU ~1 h. Kill: corr(XC, raw) > 0.95.
- Novelty: chance-match correction not tried.
- Value/cost: Med; Low.

### B05 — Binomial peak significance (MS Amanda)
- Source: MS Amanda, a universal identification algorithm optimized for high accuracy tandem mass spectra; Dorfer et al.; J Proteome Res 2014; https://pmc.ncbi.nlm.nih.gov/articles/PMC4119474 (read: full text)
- Core idea: the probability that ≥n of N peaks match by chance, with p = the m/z fraction covered by theoretical ions; 11–22% more PSMs than Mascot/SEQUEST.
- CASMI signal: S_bin(c) = −log10 P(X ≥ n_c), X ~ Bin(N, p_c), with p_c ∝ c's unique fragment masses × tolerance.
- Hypothesis: +0.03 AUCsf over the explained-peak count.
- Experiment: scipy binom.sf on the existing enumeration; CPU <1 h. Kill: gain < 0.01.
- Novelty: calibration for fragment-set size not tried.
- Value/cost: Med; Low.

### B06 — Feature-rich forward-model comparison (MS²Rescore)
- Source: MS²Rescore: Data-driven rescoring dramatically boosts immunopeptide identification rates; Declercq et al.; Mol Cell Proteomics 2022; https://pmc.ncbi.nlm.nih.gov/articles/PMC9411678 (read: abstract only)
- Core idea: predicted-spectrum features in Percolator; identification rate +46% vs standard Percolator.
- CASMI signal: ~20 Pred-vs-observed features (matched log-intensity Spearman, predicted recall, observed-TIC precision, log-ratio MSE, top-5 presence), split by m/z half, with min/mean/max over spectra.
- Hypothesis: ΔMRR ≥ +0.006 over the single forward score.
- Experiment: numpy on cached Pred; CPU <2 h. Kill: ΔMRR < +0.003.
- Novelty: this decomposition is untried.
- Value/cost: Med; Low.

### B07 — Collision-energy calibration (Oktoberfest)
- Source: Oktoberfest: open-source spectral library generation and rescoring pipeline based on Prosit; Picciani et al.; Proteomics 2023; https://oktoberfest.readthedocs.io/en/stable/ (read: docs; paper abstract only)
- Core idea: predicts the top 1,000 target PSMs over an NCE grid and keeps the NCE with the highest spectral angle.
- CASMI signal: CE-conditioned scores at ĈE = CE_nominal + Δ(adduct, polarity), with Δ fitted on confident library matches.
- Hypothesis: optimal |Δ| ≥ 3 eV; AUCsf +0.01.
- Experiment: Δ grid ±15 eV on 100 molecules; T4 ~3 h. Kill: |Δ| < 3 eV.
- Novelty: calibration is not fine-tuning.
- Value/cost: Med; Med.

### B08 — Sparsity-debiased entropy similarity (MSBooster)
- Source: MSBooster: improving peptide identification rates using deep learning-based features; Yang et al.; Nat Commun 2023; https://github.com/Nesvilab/MSBooster (read: docs; paper abstract only)
- Core idea: the docs say unweighted entropy similarity is biased toward shorter peptides (fewer fragments) and correct it as W = U·√S_P (S_P = entropy of the predicted spectrum).
- CASMI signal: W(c) on Pred plus the top-20 intersection, so isomers with sparse predictions stop winning on one base peak.
- Hypothesis: within same-formula pairs, raw similarity is biased by S_P (|ρ| ≥ 0.1); W gains ≥0.015 AUCsf.
- Experiment: U, S_P and W; partial correlation; CPU <1 h. Kill: no bias.
- Novelty: debiasing not tried.
- Value/cost: Med; Low.

### B09 — Fragment co-variation across CE (DIA-NN)
- Source: DIA-NN: neural networks and interference correction enable deep proteome coverage in high throughput; Demichev et al.; Nat Methods 2020; https://doi.org/10.1038/s41592-019-0638-x (read: abstract only)
- Core idea: picks the fragment whose elution profile best correlates with the others, discounting interference.
- CASMI signal: the CE ladder replaces elution. Take the Spearman between each explained peak's minimal cleavage depth under c and its CE slope; deeper fragments should rise with CE.
- Hypothesis: AUCsf ≥ 0.56 and ρ < 0.3 on molecules with ≥2 CEs.
- Experiment: per-peak slopes plus depths from the enumeration; CPU <1 h. Kill: AUCsf < 0.53.
- Novelty: candidate-specific, unlike the acquisition prior.
- Value/cost: Med; Low.

### B10 — Joint non-negative deconvolution (CHIMERYS)
- Source: Unifying the analysis of bottom-up proteomics data with CHIMERYS; Frejno et al.; Nat Methods 2025; https://pmc.ncbi.nlm.nih.gov/articles/PMC12074992/ (read: full text)
- Core idea: each spectrum is a non-negative, L1-regularized combination of predicted spectra (λ by AICc) that splits shared peaks; PSMs +74% vs Sequest HT (ion trap).
- CASMI signal: β_c/Σβ from obs ≈ Σ β_c·Pred_c, fitted jointly over the top-20. Fragments shared by isomers are split, so unique ones decide.
- Hypothesis: +0.02 AUCsf over cosine; ΔMRR ≥ +0.005; ρ ≤ 0.6.
- Experiment: sklearn LassoLarsIC(positive=True) per spectrum; CPU <1 h. Kill: gain < 0.01.
- Novelty: candidates compete rather than being scored independently.
- Value/cost: High; Low.

### B11 — Generator likelihood as score (Casanovo-DB)
- Source: A learned score function improves the power of mass spectrometry database search; Ananth et al.; Bioinformatics 2024; https://pmc.ncbi.nlm.nih.gov/articles/PMC11211853/ (read: full text)
- Core idea: scores database candidates by teacher-forced de novo likelihood; 35–88% more peptides at 1% FDR than XCorr, Hyperscore or Andromeda.
- CASMI signal: per-token mean log-likelihood of each candidate under the team's conditional generator (e.g., FRIGID), averaged over 5 SMILES.
- Hypothesis: AUCsf ≥ 0.60; ρ ≤ 0.6 vs f·z.
- Experiment: teacher-forced passes, 500×60×5; T4 ~1–2 h. Kill: ρ > 0.85.
- Novelty: the generator has never scored panels.
- Value/cost: Med-High; Low-Med.

### B12 — Denoising stability (InstaNovo+)
- Source: InstaNovo enables diffusion-powered de novo peptide sequencing in large-scale proteomics experiments; Eloff et al.; Nat Mach Intell 2025; https://doi.org/10.1038/s42256-025-01019-5 (read: abstract only)
- Core idea: diffusion iteratively refines whole sequences, starting from InstaNovo's output; knapsack beam search enforces the precursor mass.
- CASMI signal: fixed-point rate. Mask 30% of a candidate and denoise 8× with spectrum-conditioned infilling; score the fraction returning the same InChIKey-14, plus drift votes to other panel members.
- Hypothesis: AUCsf ≥ 0.58.
- Experiment: top-20 × 8 samples; T4 3–5 h. Kill: AUCsf < 0.53.
- Novelty: a consistency test, not generation.
- Value/cost: Med; Med.

### B13 — Graded targets + panel context (RankNovo)
- Source: Universal Biological Sequence Reranking for Improved De Novo Peptide Sequencing; Qiu et al.; ICML 2025; https://arxiv.org/abs/2505.17552 (read: full text)
- Core idea: listwise row/column attention over a candidate MSA, regressing mass deviation from the truth instead of binary labels; recall 0.660 vs 0.623.
- CASMI signal: graded LambdaMART relevance by structural distance to the truth, plus panel-context features (score minus same-formula mean, rank within scaffold).
- Hypothesis: ΔMRR ≥ +0.006 vs binary labels.
- Experiment: RDKit distances; LightGBM label_gain; CPU <3 h. Kill: ΔMRR < +0.003.
- Novelty: changes targets and context, not embeddings.
- Value/cost: High; Low.

### B14 — Candidate-unit ladders (Spectralis)
- Source: Deep learning-driven fragment ion series classification enables highly precise and sensitive de novo peptide sequencing; Klaproth-Andrade et al.; Nat Commun 2024; https://pmc.ncbi.nlm.nih.gov/articles/PMC10762064 (read: full text)
- Core idea: convolutions gapped by residue masses link ion series; Casanovo recall at 90% precision rose from 0.25 to 0.44.
- CASMI signal: intensity-weighted peak pairs separated by c's own BRICS unit masses (sugars, OMe, prenyl, acyl), plus the longest chain.
- Hypothesis: AUCsf ≥ 0.57; ρ ≤ 0.4.
- Experiment: BRICS plus a peak-difference matrix; CPU <1 h. Kill: partial ρ > 0.8 with neutral-loss features.
- Novelty: peak→peak and keyed to each candidate.
- Value/cost: Med; Low.

### B15 — Fragment rarity (MaRaCluster)
- Source: MaRaCluster: a fragment rarity metric for clustering fragment spectra in shotgun proteomics; The & Käll; J Proteome Res 2016; https://www.pubmed.gov/26653874/ (read: abstract only)
- Core idea: rare shared peaks count as stronger evidence; up to 40% more peptides.
- CASMI signal: explained intensity weighted by IDF = −log P(peak at m | precursor bin, adduct), estimated from train.
- Hypothesis: +0.02 AUCsf over intensity weighting.
- Experiment: occurrence table from the train spectra; CPU ~2 h. Kill: gain < 0.01.
- Novelty: rarity not tried.
- Value/cost: Med; Low.

### B16 — Test–test networking (falcon)
- Source: Large-scale tandem mass spectrum clustering using fast nearest neighbor searching; Bittremieux et al.; Rapid Commun Mass Spectrom 2021; https://pmc.ncbi.nlm.nih.gov/articles/PMC8709870 (read: abstract only)
- Core idea: clusters 25 M spectra with hashed vectors and nearest-neighbour indexes.
- CASMI signal: link unlabelled test molecules by shifted cosine. A candidate's bonus is the max over the neighbour's top-5 of P·Tanimoto, counted when the formula difference equals Δm.
- Hypothesis: ≥15% of molecules have neighbours; subgroup ΔMRR ≥ +0.02.
- Experiment: kNN on the validation queries; CPU <2 h. Kill: coverage < 5%.
- Novelty: transductive among unknowns.
- Value/cost: Med; Low.

### B17 — Mass-shift histogram (PTM-Shepherd)
- Source: PTM-Shepherd: analysis and summarization of post-translational and chemical modifications from open search results; Geiszler et al.; Mol Cell Proteomics 2021; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7950090/ (read: abstract only)
- Core idea: histograms open-search mass shifts (0.0002 Da bins), then picks and annotates recurring peaks.
- CASMI signal: the test-set histogram of analog Δm; the log density at each analog-propagated candidate's Δm becomes a prior.
- Hypothesis: subgroup ΔMRR ≥ +0.01.
- Experiment: KDE; CPU minutes. Kill: gain < 0.005.
- Novelty: data-driven offsets not tried.
- Value/cost: Low-Med; Low.

### B18 — Weakest-part evidence (cross-linking)
- Source: Matching cross-linked peptide spectra: only as good as the worse identification; Trnka et al.; Mol Cell Proteomics 2014; https://escholarship.org/uc/item/6xd141s9 (read: abstract only)
- Core idea: metrics for the less confident peptide discriminate correct cross-links best.
- CASMI signal: split candidates at inter-unit bonds, measure the explained intensity of fragments that distinctly contain each part, and take the minimum. Wrong positional isomers fail on the substituted part.
- Hypothesis: AUCsf ≥ 0.58 on same-scaffold pairs.
- Experiment: RDKit splitting plus atom-mapped fragments; CPU ~2 h. Kill: AUCsf < 0.54.
- Novelty: needs no analog, unlike ModiFinder-like localization.
- Value/cost: Med; Low.

### B19 — Glycoside cross-ring rules
- Source: A systematic nomenclature for carbohydrate fragmentations in FAB-MS/MS spectra of glycoconjugates; Domon & Costello; Glycoconj J 1988; https://link.springer.com/doi/10.1007/BF01049915 (read: abstract only; see Waridel et al. 2001, https://archive-ouverte.unige.ch/unige:11813)
- Core idea: separates glycosidic from cross-ring cleavages. 6-C and 8-C flavonoid C-glycosides differ in the product-ion spectra of their [M+H−120]⁺ (0,2X) fragments.
- CASMI signal: log-odds P(E_C, E_O | glycoside type by SMARTS), where E_C is the M−120/−90 intensity and E_O the Y0 sugar losses; learned on train.
- Hypothesis: pair AUC ≥ 0.70 on C- vs O-glycoside isomers.
- Experiment: SMARTS plus naive Bayes; CPU <1 h. Kill: <3% of molecules affected.
- Novelty: losses conditioned on the candidate's type.
- Value/cost: Med; Low.

### B20 — Class-template likelihood (LipidBlast)
- Source: LipidBlast in silico tandem mass spectrometry database for lipid identification; Kind et al.; Nat Methods 2013; https://pubmed.ncbi.nlm.nih.gov/23817071/ (read: abstract only)
- Core idea: 212,516 spectra generated from class-specific fragmentation templates.
- CASMI signal: auto-mined class × adduct templates (high-lift ions and losses); naive-Bayes likelihood of the query under the candidate's class.
- Hypothesis: pair AUC ≥ 0.62 on isomers from different classes.
- Experiment: class labels plus a lift filter; CPU ~3 h. Kill: ρ > 0.8 with f·z.
- Novelty: a generative class likelihood.
- Value/cost: Med; Med.

### B21 — DP4 calibrated likelihood
- Source: Assigning stereochemistry to single diastereoisomers by GIAO NMR calculation: the DP4 probability; Smith & Goodman; J Am Chem Soc 2010; https://doi.org/10.1021/ja105035r (read: authors' DP4 web pages only)
- Core idea: a Student-t model of the errors between computed and experimental shifts gives each candidate a probability of being correct.
- CASMI signal: per-peak log-ratio errors under a t fitted on train, plus Bernoulli terms for absent predicted peaks and unpredicted peaks; softmax over the panel.
- Hypothesis: +0.02 AUCsf over cosine on the same Pred.
- Experiment: Pred for 20k held-out train structures (T4 ~2 h). Kill: gain < 0.01.
- Novelty: a calibrated likelihood with penalties for absent peaks.
- Value/cost: High; Med.

### B22 — Multi-predictor consensus (CASE)
- Source: Computer Assisted Structure Elucidation (CASE): current and future perspectives; Elyashberg & Argyropoulos; Magn Reson Chem 2021; https://pubmed.ncbi.nlm.nih.gov/33197069/ (read: abstract only; case study read in full: https://www.acdlabs.com/blog/wheldone/)
- Core idea: ranks candidates under three independent 13C predictors. One can fail (20 vs 2–2.5 ppm) when its database lacks similar structures.
- CASMI signal: the median error across predictors, the worst strong-peak deviation, the predictor spread, and each predictor's nearest-train Tanimoto (applicability domain).
- Hypothesis: ΔMRR ≥ +0.004, concentrated at low training similarity.
- Experiment: cached predictions; CPU <2 h. Kill: ΔMRR < +0.002.
- Novelty: applicability gating not tried.
- Value/cost: Med; Low.

### B23 — Sim-to-real pretraining (IR transformer)
- Source: Leveraging infrared spectroscopy for automated structure elucidation; Alberts et al.; Commun Chem 2024; https://pmc.ncbi.nlm.nih.gov/articles/PMC11569215 (read: abstract only)
- Core idea: pretrains on 634,585 simulated spectra and fine-tunes on 3,453 real ones; top-1 scaffold accuracy 84.5%.
- CASMI signal: an FPNet pretrained on simulated spectra of COCONUT natural products absent from train.
- Hypothesis: MRR +0.02 where nearest-train Tanimoto < 0.5.
- Experiment: simulate 100k × 2 CEs (T4 ~3 h). Kill: no gain at low similarity.
- Novelty: overlaps MIST augmentation if that covered COCONUT.
- Value/cost: Med; High.

### B24 — Free-spectrum validation (R-free)
- Source: Free R value: a novel statistical quantity for assessing the accuracy of crystal structures; Brünger; Nature 1992; https://www.nature.com/articles/355472a0 (read: abstract only)
- Core idea: withholding ~10% of reflections from refinement exposes overfitted models.
- CASMI signal: leave-one-spectrum-out stability (mean held-out score, worst held-out rank).
- Hypothesis: ΔMRR ≥ +0.003 on molecules with ≥3 spectra.
- Experiment: jackknife over per-spectrum scores; CPU minutes. Kill: ΔMRR < +0.002.
- Novelty: partly overlaps multi-view selection.
- Value/cost: Low-Med; Low.

## Ranked shortlist (best 8)
1. B10 joint deconvolution: isomer-unique peaks decide; CPU only.
2. B03 decoy hubness z-score: calibrates every existing score.
3. B21 DP4 likelihood: penalizes missing strong predicted peaks.
4. B13 graded relevance + panel context: a cheap change to the ranker.
5. B11 generator likelihood: a new functional form.
6. B05 binomial significance (B04 as a variant): removes the bias toward large fragment sets.
7. B19 glycoside rules: targeted at plant extracts.
8. B18 weakest-part evidence: works on positional isomers without an analog.
