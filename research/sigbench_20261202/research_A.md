# Domain A: new ranking signals from the MS/MS identification literature (24 sources, checked 2026-12-02)

**Conventions.**
- Bench: about 500 validation molecules × the base's top-60.
- ΔMRR: cross-validated gain of base⊕s, with a paired bootstrap CI.
- R/L: rescues divided by losses.
- AUC_sf: same-formula pairwise AUC.
- ρ: within-molecule Spearman correlation with the base.
- Default kill: the ΔMRR CI contains 0, or R/L<1.5, or ρ>0.8.
- T: Morgan-r2 Tanimoto. p_jk: base softmax of candidate k of molecule j. f̂: FPNet fingerprint.
- Net: query molecules linked if their best spectrum-pair entropy similarity is ≥0.6 (or MS2DeepScore ≥0.8).
- Clustered panel: A01–A07 need about 500 extra held-out molecules sampled as related clusters, plus one LB probe, because test density can only be seen inside a submission.
- Swap control (A16): recompute s with a donor spectrum (same adduct, nearby m/z). A real spectral signal loses at least half of its gain.

### A01 — NAP: consensus across co-test unknowns
- Source: Propagating annotations of molecular networks using in silico fragmentation; da Silva et al.; PLoS Comput Biol 2018; https://doi.org/10.1371/journal.pcbi.1006089 (read: full text, partial)
- Core idea: re-ranks MetFrag lists by T to the neighbours' top-10 candidates (Consensus) or library hits (Fusion). On NIST17, mean rank went from 14.7 to 10.2 (Consensus) and 4.7 (Fusion).
- CASMI signal: s(c,i)=Σ_{j∈N(i)} w_ij·max_{k≤10} p_jk·T(c,c_jk).
- Hypothesis: on connected molecules, ΔMRR≥0.015 with R/L≥2.
- Experiment: clustered panel and bulk T (CPU minutes), then one LB probe. Kill if the connected-subset CI contains 0.
- Novelty vs tried: evidence from unlabelled co-test molecules, which helps class 2/3.
- Value/cost: High (if the test set is dense) / Low.

### A02 — ZODIAC: joint inference
- Source: Database-independent molecular formula annotation using Gibbs sampling through ZODIAC; Ludwig et al.; Nat Mach Intell 2020; https://doi.org/10.1038/s42256-020-00234-6 (read: bioRxiv full text, partial)
- Core idea: joint formula assignment over a network weighted by shared fragments and losses, solved by Gibbs sampling. On the Euphorbia set, correct formulas rose from 50.8% to 97.0%.
- CASMI signal: marginal P(a_i=c) ∝ Πp_i(a_i)·Πexp(β·w_ij·T(a_i,a_j)), with library hits as anchors.
- Hypothesis: beats A01 by ≥0.005 MRR on components with ≥3 nodes.
- Experiment: mean-field (20 iterations), β tuned within the fold; CPU seconds. Kill if ≤A01.
- Novelty vs tried: joint and iterative, so class-1 confidence flows along chains.
- Value/cost: Med-High / Low.

### A03 — MetDNA3: reaction-pair propagation
- Source: Knowledge and data-driven two-layer networking for accurate metabolite annotation in untargeted metabolomics; Zhang, Zeng, Yin, Zhu; Nat Commun 2025; https://doi.org/10.1038/s41467-025-63536-6 (read: full text, partial)
- Core idea: propagates only along reaction pairs (2.44 M) that have MS2 support. Top-3 was 84.4% vs 65.6% for MetDNA2. Reaction edges beat structural-similarity edges (73.3% vs 65.1%).
- CASMI signal: s(c)=max_a sim(q,a)³·RP(c,a). RP=1 if c=a ± one tailoring reaction (O, CH2, hexose, pentose, acyl…) that matches the precursor mass difference.
- Hypothesis: AUC_sf +0.02 and ΔMRR≥0.005 on molecules with analog support.
- Experiment: about 40 RDKit reaction SMARTS × top-20 shifted analogs, matched on InChIKey-14 (~1 CPU-hour). Kill if AUC_sf gain <0.01.
- Novelty vs tried: an exact reaction link replaces T. Reaction rules were tried only for generation.
- Value/cost: Med / Med.

### A04 — NetID: global ILP with test-level exclusivity
- Source: Metabolite discovery through global annotation of untargeted metabolomics data; Chen et al.; Nat Methods 2021; https://doi.org/10.1038/s41592-021-01303-3 (read: full text, partial)
- Core idea: an integer linear program (ILP) picks one annotation per peak and one transformation per edge (25 biochemical + 59 abiotic mass differences). Errors were about 10× fewer than without global optimisation.
- CASMI signal: ILP over the test molecules (node = base, edges = A01/A03). Our extension: same-formula molecules cannot share an InChIKey-14 (soft demotion).
- Hypothesis: exclusivity alone gives ΔMRR≥0.003 with R/L≥2 on same-formula groups.
- Experiment: CP-SAT or Hungarian assignment per formula group (seconds). Kill if R/L<1.5. Check the test set has no 2D duplicates.
- Novelty vs tried: the first signal using exclusivity across molecules.
- Value/cost: Med / Low.

### A05 — SNAP-MS: formula sets to compound families
- Source: Annotation of natural product compound families using molecular networking topology and structural similarity fingerprinting; Morehouse et al.; Nat Commun 2023; https://doi.org/10.1038/s41467-022-35734-z (read: abstract + summary)
- Core idea: formula pairs and triples fall in one compound family in >95% and >97% of cases (Dice≥0.75 families; extended to COCONUT). 7 of 11 families were confirmed.
- CASMI signal: the fraction of i's Net-neighbour formulas present in c's family (COCONUT and train structures with Dice≥0.75 to c).
- Hypothesis: AUC_sf≥0.60, ρ<0.5, ΔMRR≥0.005 on connected molecules.
- Experiment: FPSim2 Dice search, 30k×0.8 M (CPU ~1 h). Kill if AUC_sf<0.55.
- Novelty vs tried: uses only the neighbours' formulas.
- Value/cost: Med / Med.

### A06 — ConCISE: class vote per subnetwork
- Source: ConCISE: Consensus Annotation Propagation of Ion Features in Untargeted Tandem Mass Spectrometry Combining Molecular Networking and In Silico Metabolite Structure Prediction; Quinlan et al.; Metabolites 2022; https://doi.org/10.3390/metabo12121275 (read: abstract only)
- Core idea: a subnetwork gets one class when ≥50% (superclass) or ≥70% (class) of CANOPUS calls agree. Up to 76% of features were consistently annotated.
- CASMI signal: for each Net component, the p-weighted NPClassifier class of members' top-10 candidates; s(c)=agreement·1[class(c)=consensus].
- Hypothesis: R/L≥2, ΔMRR≥0.004, and ρ<0.5 with A01.
- Experiment: run NPClassifier offline on all candidates (CPU ~1 h). Kill if R/L<1.5.
- Novelty vs tried: a class consensus across molecules, not a per-candidate prior.
- Value/cost: Med / Low.

### A07 — IIMN: links across ion species
- Source: Ion identity molecular networking for mass spectrometry-based metabolomics in the GNPS environment; Schmid et al.; Nat Commun 2021; https://doi.org/10.1038/s41467-021-23953-9 (read: abstract only)
- Core idea: ion species of one compound fragment differently, which splits families. Linking them raised connectivity; one network shrank by 56%.
- CASMI signal: Net edges from same-adduct spectrum pairs across all ion species of both molecules, plus MS2DeepScore across adducts. These edges feed A01–A06.
- Hypothesis: the connected fraction rises 30% (relative) and A01's gain rises 20%.
- Experiment: rebuild Net with and without these edges (CPU minutes). Kill if density gain <10%.
- Novelty vs tried: multi-view data is used for edges, not for scoring.
- Value/cost: Low-Med / Low.

### A08 — MS2DeepScore 2: similarity across polarities
- Source: Bridging polarities in metabolomics: Cross-ionization mode chemical similarity prediction between tandem mass spectra; de Jonge et al.; bioRxiv 2024 (v5 2025); https://doi.org/10.1101/2024.03.25.586580 (read: abstract + README)
- Core idea: a Siamese model predicts Tanimoto between any two spectra, including positive vs negative mode. It was trained on >500k GNPS/MoNA/MassBank/MSnLib spectra (no NIST listed).
- CASMI signal: s(c)=max_a ŝ(q,a)³·T(c,a), where ŝ is the predicted Tanimoto and analogs come from both polarities.
- Hypothesis: ΔMRR≥0.005, and ≥0.01 for negative-mode queries.
- Experiment: embed 2.5 M spectra (GPU <1 h), retrieve top-50 with FAISS, and retrain without validation InChIKeys (GPU ~4 h). Kill if the CI contains 0 after retraining.
- Novelty vs tried: learned structural similarity and analogs from the other polarity.
- Value/cost: Med / Low.

### A09 — Spec2Vec
- Source: Spec2Vec: Improved mass spectral similarity scoring through learning of structural relationships; Huber et al.; PLoS Comput Biol 2021; https://doi.org/10.1371/journal.pcbi.1008724 (read: abstract only)
- Core idea: Word2Vec on co-occurring peaks and losses tracks structural similarity better than cosine (~13k GNPS molecules).
- CASMI signal: the propagation score over Spec2Vec-retrieved analogs.
- Hypothesis: Jaccard overlap with entropy-similarity analogs <0.5, and ΔMRR≥0.003.
- Experiment: gensim on train.parquet (CPU ~3 h). Kill if Jaccard>0.7.
- Novelty vs tried: a distributional (not masked) embedding, giving new analog sets.
- Value/cost: Low-Med / Low.

### A10 — MS2LDA 2.0 motifs
- Source: Large-scale discovery and annotation of hidden substructure patterns in mass spectrometry profiles; Torres Ortega et al.; bioRxiv 2025; https://doi.org/10.1101/2025.06.19.659491 (read: abstract only)
- Core idea: Mass2Motif topic models of fragments and losses, up to 14× faster, with automated annotation (median substructure overlap 0.75–0.95).
- CASMI signal: fit LDA on a train sample plus the test spectra; learn substructure log-odds per motif from train. s(c)=Σ_m θ_q(m)·logodds_m(c).
- Hypothesis: AUC_sf≥0.58, ρ<0.4 vs f·z, ΔMRR≥0.003.
- Experiment: 300k spectra, 500 motifs (CPU ~6 h). Kill if AUC_sf<0.55.
- Novelty vs tried: unsupervised, uses losses, and adapts to the test set.
- Value/cost: Low-Med / Med.

### A11 — MESSAR association rules
- Source: MESSAR: Automated recommendation of metabolite substructures from tandem mass spectra; Liu et al.; PLoS One 2020; https://doi.org/10.1371/journal.pone.0226770 (read: abstract only)
- Core idea: rule mining links spectral features to substructures; 8,378 GNPS rules, checked against decoys.
- CASMI signal: sum over fired high-lift rules (peak/loss bin → SMARTS): +log lift if c contains the substructure, a penalty if not.
- Hypothesis: R/L≥2 and ΔMRR≥0.004.
- Experiment: FP-growth over 1 M spectra × 2k SMARTS (CPU ~8 h). Kill if R/L<1.5.
- Novelty vs tried: sparse diagnostic peaks with penalties for absent substructures.
- Value/cost: Med / Med.

### A12 — CANOPUS: class consistency
- Source: Systematic classification of unknown metabolites using high-resolution fragmentation mass spectra; Dührkop et al.; Nat Biotechnol 2021; https://doi.org/10.1038/s41587-020-0740-8 (read: abstract only)
- Core idea: predicts 2,497 compound classes from spectra, including classes with no training spectra.
- CASMI signal: s(c)=log p(NPClassifier class of c | spectra) from heads on the FPNet embedding. Off-the-shelf alternative: Spec2Class (43 plant superclasses, 73% accuracy; https://doi.org/10.1101/2024.03.17.585408).
- Hypothesis: ≥30% of failure pairs differ in class; on those pairs AUC_sf≥0.65.
- Experiment: label train with NPClassifier and train the heads (GPU <1 h). Kill if class disagreement <15%.
- Novelty vs tried: conditioned on the spectrum, so not an NP-likeness prior.
- Value/cost: Med / Low.

### A13 — MetFrag statistical scoring
- Source: Improving MetFrag with statistical learning of fragment annotations; Ruttkies, Neumann, Posch; BMC Bioinformatics 2019; https://doi.org/10.1186/s12859-019-2954-7 (read: abstract only)
- Core idea: two Bayesian terms built from learned peak→fragment-structure probabilities. On CASMI 2016 (87 spectra), top-1 rose from 5 to 21 and top-10 from 39 to 55.
- CASMI signal: s(c)=Σ_peaks log P(fragment ECFP | peak bin), with counts from MetFrag-style assignments of true train structures.
- Hypothesis: AUC_sf 0.03 above parsimony; ΔMRR≥0.008 with R/L≥2.
- Experiment: run the current fragmenter on 200k train spectra (CPU ~12 h). Kill if ΔMRR<0.003.
- Novelty vs tried: a learned likelihood instead of hand-set parsimony.
- Value/cost: Med-High / Med.

### A14 — MS-FINDER hydrogen-rearrangement rules
- Source: Hydrogen Rearrangement Rules: Computational MS/MS Fragmentation and Structure Elucidation Using MS-FINDER Software; Tsugawa et al.; Anal Chem 2016; https://doi.org/10.1021/acs.analchem.6b00770 (read: full text, partial)
- Core idea: nine hydrogen-rearrangement (HR) rules explain 78.4% (MassBank) and 84.8% (GNPS) of fragment ions. Scores add bond-energy and HR penalties. The correct isomer is in the top-3 82.1% of the time (top-1 64.3%).
- CASMI signal: the intensity-weighted fraction of peaks from HR-resolved cleavages, minus penalties for irregular H shifts and high bond dissociation energy (BDE).
- Hypothesis: AUC_sf 0.02 above unconstrained ±H coverage.
- Experiment: add rule checks and a BDE table to the fragmenter (CPU ~4 h). Kill if the gain <0.01.
- Novelty vs tried: judges whether explanations are plausible, not how many there are.
- Value/cost: Med / Med.

### A15 — molDiscovery likelihood ratio
- Source: MolDiscovery: learning mass spectrometry fragmentation of small molecules; Cao et al.; Nat Commun 2021; https://doi.org/10.1038/s41467-021-23986-0 (read: abstract only)
- Core idea: fragmentation graphs from bridges and 2-cuts, plus a learned probabilistic model of bond types. It found about 6× more molecules (3,185 at 0% FDR) in about 8 M GNPS spectra.
- CASMI signal: LLR=Σ_frag[obs·log(p_t/p_0)+(1−obs)·log((1−p_t)/(1−p_0))], with p_t per bond type × depth from train.
- Hypothesis: AUC_sf≥0.62, ρ<0.6, ΔMRR≥0.006.
- Experiment: count p_t on 300k train spectra (CPU ~8 h). Kill if AUC_sf<0.57.
- Novelty vs tried: penalises predicted fragments that are missing; parsimony only counts present ones.
- Value/cost: Med-High / Med.

### A16 — Exclusive coverage and spectrum-swap audit
- Source: Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5: Reranking gains, candidate priors and spectrum dependence; Xue, Wu, Zhang; arXiv 2026; https://arxiv.org/abs/2611.28096 (read: full text, partial)
- Core idea: coverage counts only peaks explained by fewer shortlist candidates than the median (√I weights). Feasibility features add 2.5 points of R@1. A training-mean spectrum still reaches 13.75% R@1, which shows candidate priors. No same-formula gain was detectable.
- CASMI signal: c_j=Σ_p √I_p[h_jp−median_k h_kp]₊/Σ_p √I_p, from existing fragment matches.
- Hypothesis: AUC_sf 0.02 above raw coverage.
- Experiment: transform the existing matches (CPU minutes) and run the swap control on all signals. Kill if the gain <0.01.
- Novelty vs tried: the swap control catches NP-likeness-type leaks before the LB.
- Value/cost: Med / Low.

### A17 — CSI:IOKR kernel regression
- Source: Fast metabolite identification with Input Output Kernel Regression; Brouard et al.; Bioinformatics 2016; https://doi.org/10.1093/bioinformatics/btw246 (read: abstract only)
- Core idea: regresses spectra into a candidate-kernel space and ranks by pre-image score; state-of-the-art accuracy, orders of magnitude faster.
- CASMI signal: local kernel ridge regression (KRR), α=(K+λI)⁻¹k(q) over the 500 nearest train spectra; s(c)=Σ_i α_i·MinMax(y_i,c).
- Hypothesis: AUC_sf 0.02 above max-analog propagation.
- Experiment: one 500×500 solve per query (CPU ~10 min in total). Kill if ρ>0.85 with propagation.
- Novelty vs tried: a regularised regression over many analogs replaces max_a sim³·T.
- Value/cost: Med / Low.

### A18 — FT-BLAST tree alignment
- Source: Identifying the Unknowns by Aligning Fragmentation Trees; Rasche et al.; Anal Chem 2012; https://doi.org/10.1021/ac300304u (read: abstract only)
- Core idea: aligns fragmentation trees to find analogs; the clusters agree with known compound classes.
- CASMI signal: analog retrieval by tree-alignment score, then propagation.
- Hypothesis: these analogs' mean T to the answer is 0.05 above entropy-similarity analogs.
- Experiment: offline SIRIUS trees for validation plus 100k train spectra (CPU 1–2 days). Kill if the T gain <0.02.
- Novelty vs tried: respects tree topology, unlike neutral-loss matching.
- Value/cost: Low-Med / High.

### A19 — COSMIC confidence gating
- Source: High-confidence structural annotation of metabolites absent from spectral libraries; Hoffmann et al.; Nat Biotechnol 2022; https://doi.org/10.1038/s41587-021-01045-9 (read: abstract only)
- Core idea: confidence from kernel-density P-values and an SVM with constrained feature directions; 1,715 high-confidence annotations from 17,400 experiments.
- CASMI signal: per-molecule confidence (top-1 gap, P-value) × each new signal, as stacker interactions.
- Hypothesis: gating beats global weights by ≥0.003 MRR.
- Experiment: add the interactions to the CV stacker (CPU minutes). Kill if <0.002.
- Novelty vs tried: confidence gates the mixing rather than triggering abstention.
- Value/cost: Low-Med / Low.

### A20 — MSNovelist decoder as a scorer
- Source: MSNovelist: de novo structure generation from mass spectra; Stravs et al.; Nat Methods 2022; https://doi.org/10.1038/s41592-022-01486-3 (read: abstract only)
- Core idea: generates SMILES from a predicted fingerprint plus the formula; 25% top-1 on 3,863 GNPS spectra.
- CASMI signal: s(c)=mean log p(SMILES_c | f̂, formula) over 5 randomised SMILES, which fits fingerprint bits jointly.
- Hypothesis: AUC_sf≥0.60, ρ<0.6 vs f·z, ΔMRR≥0.005.
- Experiment: train the decoder on 1 M COCONUT and train structures (GPU ~4 h). Kill if ρ>0.85.
- Novelty vs tried: re-scores candidates by likelihood instead of generating new ones.
- Value/cost: Med / Med.

### A21 — TIMA taxonomic consistency
- Source: Taxonomically Informed Scoring Enhances Confidence in Natural Products Annotation; Rutz et al.; Front Plant Sci 2019; https://doi.org/10.3389/fpls.2019.01329 (read: abstract only). Data: LOTUS, https://doi.org/10.7554/eLife.70780
- Core idea: reweights candidates by taxonomic distance to the sample; F1 rose 1.5–7× on 2,107 molecules.
- CASMI signal: infer test-set taxa from confident class-1 hits via LOTUS. Score only LOTUS-listed candidates; give the others the median, so membership cannot leak.
- Hypothesis: ΔMRR≥0.008 on pseudo-extract panels and ≤0.001 with shuffled taxa.
- Experiment: real vs shuffled taxa (CPU hours). Kill if real minus shuffled <0.003.
- Novelty vs tried: the taxon is inferred from the test set, with a leak control.
- Value/cost: Med / Low-Med.

### A22 — MARASON retrieval-augmented forward model
- Source: Neural Graph Matching Improves Retrieval Augmented Generation in Molecular Machine Learning; Wang, Wang, Manjrekar, Coley; ICML 2025; https://arxiv.org/abs/2502.17874 (read: full text, partial)
- Core idea: ICEBERG plus graph matching to the nearest reference molecule. On NIST20 isomer-decoy lists, top-1 was 27.8% vs 18.9% for ICEBERG.
- CASMI signal: z-scored entropy similarity between the query and the MARASON prediction, with references from train.
- Hypothesis: ΔMRR≥0.006 over a base that already includes ICEBERG and GLACIER.
- Experiment: retrain with ms-pred on a 300k subsample (the published weights are trained on NIST20 and cannot be used); GPU 1–2 days. Kill if ΔMRR<0.003.
- Novelty vs tried: transfers real analog intensities at the fragment level.
- Value/cost: Med-High / High.

### A23 — SCARF presence likelihood
- Source: Prefix-Tree Decoding for Predicting Mass Spectra from Molecules; Goldman et al.; NeurIPS 2023; https://arxiv.org/abs/2303.06470 (read: abstract only)
- Core idea: decodes the set of product subformulae (prefix tree), then predicts their intensities.
- CASMI signal: Bernoulli log-likelihood of which subformulae are present or absent, ignoring intensities. A cheap variant uses ICEBERG's existing fragment formulae.
- Hypothesis: ρ<0.6 with the ICEBERG entropy score; ΔMRR≥0.004.
- Experiment: test the variant first (CPU minutes); train SCARF-Thread (GPU ~8 h) only if it passes. Kill if the variant's CI contains 0.
- Novelty vs tried: a new scoring function for forward models.
- Value/cost: Med / Low.

### A24 — GEMS isomer-graph search
- Source: GEMS: Molecular Structure Elucidation as Learned Search over Isomer Graphs; Acikalin et al.; arXiv 2026; https://arxiv.org/abs/2610.23617 (read: abstract only)
- Core idea: formula-preserving 2-switch bond edits guided by MIST fingerprint agreement. On MassSpecGym, Hit@1 was 30.2% with the target excluded.
- CASMI signal: (i) basin consensus: how many top-10 starts reach c by greedy f·z ascent; (ii) go/no-go: whether the answer is within ≤2 edits of the top-5.
- Hypothesis: (i) ΔMRR≥0.003; (ii) ≥20% of answers missing from the list are reachable.
- Experiment: RDKit 2-switch enumeration (CPU ~2 h). Kill if reachability <10%.
- Novelty vs tried: rewires bonds while preserving composition, unlike analog or reaction edits.
- Value/cost: Med / Low-Med.

## Ranked shortlist: best 8 by value/cost
1. **A01 + A02** consensus and joint inference across test molecules — High/Low. Run the clustered panel and an LB probe first.
2. **A13** learned fragment-annotation likelihood — Med-High/Med.
3. **A15** molDiscovery likelihood ratio, penalising missing fragments — Med-High/Med.
4. **A08** MS2DeepScore 2 propagation across polarities — Med/Low.
5. **A04** exclusivity among same-formula test molecules — Med/Low.
6. **A12** class-consistency heads — Med/Low.
7. **A23** presence/absence likelihood on ICEBERG outputs — Med/Low.
8. **A03** propagation over exact reaction pairs — Med/Med.

Run the A16 swap control on all eight before any LB submission.
