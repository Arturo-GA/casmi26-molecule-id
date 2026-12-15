# Domain E — chemistry, NP-biochemistry and ion-physics signals

All sources were verified online before the search budget ran out. "abstract" means I read only the abstract or index record. ESI/MS are abbreviated in titles. Thermochemistry values are from the NIST WebBook.

**Conventions:**
- AUC_sf = same-formula pairwise AUC on applicable pairs (pairs where the rule class differs).
- ΔMRR = CV gain of base⊕signal (paired bootstrap).
- LLR = log P(feature|class, adduct, CE)/P(feature|adduct, CE), fitted on train.parquet minus the validation InChIKey14s.
- Default kill: AUC_sf<0.55, |ρ_base|>0.8, or the ΔMRR CI spans 0.
- E01–E05/E17, step 0: check that low-m/z ions are recorded; if not, use precursor-referenced channels.
- E10–E18 are gated by SMARTS or NPClassifier.

### E01 — Chloride-adduct dissociation
- Source: Formation and decompositions of chloride adduct ions, [M+Cl]−, in negative ion ESI-MS; Zhu J, Cole RB; JASMS 2000; https://pubmed.ncbi.nlm.nih.gov/11073256/ (read: abstract)
- Core idea: [M+Cl]− → Cl− or [M−H]−. The ratio is set by the acidity of M vs HCl (1394.9 kJ/mol). Glycerophosphocholine loses CH3Cl.
- CASMI signal: HCl-loss yield (prec−35.9767+descendants vs survival, per CE) vs the candidate's acidity class. A −CH3Cl loss requires N+–CH3/COOCH3.
- Hypothesis: AUC_sf≥0.65 on [M+Cl]− molecules; ΔMRR≥+0.002.
- Experiment: GBM P(yield|acidity class, CE) on train; <2 CPU-h. Kill: <25 bench molecules or AUC_sf<0.58.
- Novelty: dissociation thermochemistry, not adduct presence or ratios.
- Value/cost: Med; Low.

### E02 — Formate-adduct HCOOH-loss channel
- Source: Stabilization of anionic adducts in negative ion ESI-MS; Cai Y, Cole RB; Anal Chem 2002; https://pubmed.ncbi.nlm.nih.gov/11925001/ (read: abstract)
- Core idea: adduct stability depends on the gas-phase basicities of [M−H]− and the anion, and is highest when they are similar. Glucose acidity: 1373–1407 kJ/mol.
- CASMI signal: [M+CH2O2−H]− survival vs HCOOH-loss yield (prec−46.0055) per CE. Predicted from acidity vs HCOOH (≈1445–1449 kJ/mol), nOH and sugars.
- Hypothesis: AUC_sf≥0.62 on acid/phenol vs polyol/ester/glycoside pairs; ρ_base<0.3.
- Experiment: E01 code with a formate model; <2 CPU-h. Kill: AUC_sf<0.58.
- Novelty: adduct-specific, unlike the tried CE-response prior.
- Value/cost: Med–High if formate adducts are common; Low.

### E03 — GNN gas-phase acidity
- Source: Solvation free energies of anions: from new reference data to predictive models; Nevolianis et al.; JACS 2025; https://chemrxiv.org/engage/chemrxiv/article-details/67aba69f81d2151a0200fdf6 (read: abstract)
- Core idea: 5,536 DLPNO-CCSD(T) gas-phase acidities and 8,241 pKa values, with public GNNs. Acidity MAE is ≈2–3 kcal/mol vs experiment.
- CASMI signal: per-site Δ_acidG as a continuous E01/E02 input. The most acidic atom is the charge site, scored by the explained [M−H]− intensity containing it.
- Hypothesis: +0.03 AUC_sf over the SMARTS classes in E01/E02.
- Experiment: GNN on ~30k candidates (CPU hours), then refit. Kill: Spearman(acidity, HCOOH-loss yield)<0.2.
- Novelty: a physical acidity scale, not fingerprint bits.
- Value/cost: Med; Med.

### E04 — Kinetic method on ammonium adducts
- Source: Thermochemical determinations by the kinetic method; Cooks RG et al.; Mass Spectrom Rev 1994; https://doi.org/10.1002/mas.1280130402 (read: abstract)
- Core idea: the branching of cluster-ion dissociation gives relative basicities. [M+NH4]+ ≈ M·H+·NH3, so [M+H]+ vs NH4+ tracks PA(M)−PA(NH3) (NH3: 853.6 kJ/mol, Hunter & Lias 1998).
- CASMI signal: prec−17.0265 yield vs survival/CE, predicted from the candidate's max-site PA (regressor on ~1,700 Hunter–Lias species).
- Hypothesis: AUC_sf≥0.60 on [M+NH4]+ pairs that differ in their strongest base site.
- Experiment: E01 pipeline with an NH4 model; <2 CPU-h. Kill: AUC_sf<0.57.
- Novelty: thermochemistry beyond adduct presence.
- Value/cost: Low–Med; Low.

### E05 — Chelation in Na-retaining fragments
- Source: Sodium adduct formation efficiency in ESI source; Kruve A et al.; J Mass Spectrom 2013; https://doi.org/10.1002/jms.3218 (read: abstract)
- Core idea: Na-adduct formation efficiency (SAFE) spans >4 orders of magnitude (19 compounds). O-bases beat N-bases because protonation competes, and chelation strongly raises SAFE.
- CASMI signal: share of [F+Na]+ explanations whose F holds a chelating O,O motif (diol, β-hydroxy-carbonyl, 1,3-dicarbonyl, peri-OH-ketone).
- Hypothesis: answers are ≥15 points more chelation-plausible than decoys; AUC_sf≥0.60.
- Experiment: motif SMARTS on explained atom sets, LLR on train; ≤1 CPU-day. Kill: gap<5 points.
- Novelty: chemistry inside the fragment explanations.
- Value/cost: Med; Low–Med.

### E06 — Polarity physics from pKa
- Source: Think Negative: Finding the Best Electrospray Ionization/MS Mode for Your Analyte; Liigand P et al.; Anal Chem 2017; https://hal.archives-ouvertes.fr/hal-01546359 (read: abstract)
- Core idea: on a unified ionization-efficiency (IE) scale, 33 dual-mode compounds split 46% more sensitive in negative mode, 18% in positive, 36% equal.
- CASMI signal: predicted log(IE−/IE+) from MolGpKa pKa (JCIM 2021) vs the observed polarity set.
- Hypothesis: ΔMRR≥+0.002 beyond the base adduct prior.
- Experiment: MolGpKa (~1 CPU-h); logistic on train. Kill: ρ with the adduct prior>0.8.
- Novelty: low; a redundancy check.
- Value/cost: Low; Low.

### E07 — Dehydration-site-aware precursors
- Source: Ion identity molecular networking for mass spectrometry-based metabolomics in the GNPS environment; Schmid R et al.; Nat Commun 2021; https://doi.org/10.1038/s41467-021-23953-9 (read: abstract + preprint)
- Core idea: compounds form many ion species. In-source fragments were 15% of 2,659 IIMN library entries.
- CASMI signal: for [M−H2O+H]+, [M−2H2O+H]+ and [M−H2O−H]−, explain the MS/MS from candidate-specific dehydration variants (tertiary/allylic/benzylic OH, β-hydroxy-carbonyl, COOH→acylium). Score = best variant minus intact.
- Hypothesis: AUC_sf≥0.60 on molecules with dehydrated adducts.
- Experiment: reaction SMARTS (≤5 variants), then rerun the base explainer; ~1 CPU-day. Kill: AUC_sf<0.56.
- Novelty: a structure-specific dehydrated precursor.
- Value/cost: Med; Med.

### E08 — Protonation site→charge-directed cleavage
- Source: Automated and efficient quantum chemical determination and energetic ranking of molecular protonation sites; Pracht P, Bauer CA, Grimme S; J Comput Chem 2017; https://doi.org/10.1002/jcc.24922 (read: abstract)
- Core idea: automated protomer search (Foster–Boys lone-pair/π sites, GFN-xTB ranking) for molecules up to a few hundred atoms.
- CASMI signal: share of the top-5 peaks explained by cleavages adjacent to the lowest-energy protomer's charge.
- Hypothesis: the QM version reaches AUC_sf≥0.60 on [M+H]+; a cheap most-basic-site heuristic keeps ≥70% of that.
- Experiment: CREST on top-5 candidates × 60 molecules (≤1 CPU-day). Kill: AUC_sf<0.57.
- Novelty: a mechanistic constraint; overlaps the tried bond weights.
- Value/cost: Low–Med; Med–High.

### E09 — Radical-loss capacity
- Source: Even-electron ions: a systematic study of the neutral species lost in the dissociation of quasi-molecular ions; Levsen K et al.; J Mass Spectrom 2007; https://pubmed.ncbi.nlm.nih.gov/17605143/ (read: abstract)
- Core idea: in 121 compounds, COOH, COOCH3, SO3H and NO2 give characteristic losses. Aliphatics obey the even-electron rule; aromatics (especially nitro) sometimes lose radicals.
- CASMI signal: odd-electron intensity fraction (•CH3, •OCH3, •OH, •NO2 losses) vs the candidate's radical capacity (ArOMe, nitroarene, quinone, polyphenol).
- Hypothesis: AUC_sf≥0.62 when the odd-electron fraction is ≥5%.
- Experiment: electron-parity subformula annotation, capacity SMARTS, LLR; <3 CPU-h. Kill: <3% of misses applicable.
- Novelty: radical chemistry, not yet tried.
- Value/cost: Med; Low.

### E10 — Methyl-radical ladders
- Source: Collision-induced fragmentation of deprotonated methoxylated flavonoids, obtained by ESI-MS; Justesen U; J Mass Spectrom 2001; https://pubmed.ncbi.nlm.nih.gov/11288199/ (read: abstract)
- Core idea: [M−H−15]−• is the key ion. Polymethoxylated flavonoids add [M−H−30]− and [M−H−30−28]−, and equal-mass isomers can be told apart.
- CASMI signal: •CH3-ladder length vs n(ArOCH3). C-methyl and methylenedioxy isomers should not ladder.
- Hypothesis: with ≥2 steps, candidates with fewer ArOMe than steps are correct ≤10% of the time; AUC_sf≥0.70.
- Experiment: ladder detection (10 ppm), SMARTS [c][OX2][CH3], P(ladder|n) on train; minutes. Kill: <1% of misses applicable.
- Novelty: an interpretable radical rule.
- Value/cost: Med; Low.

### E11 — Vicinal OH/OMe ortho effect
- Source: Key fragmentation patterns of aporphine alkaloids by ESI with multistage MS; Stévigny C et al.; Rapid Commun Mass Spectrom 2004; https://pubmed.ncbi.nlm.nih.gov/14978796/ (read: abstract)
- Core idea: an OH next to an aromatic OCH3 → CH3OH + CO losses. Otherwise CH3•/CH3O• radical losses dominate.
- CASMI signal: n(ortho ArOH/ArOMe pairs) vs the intensity of −32.0262 relative to −15.0235/−31.0184.
- Hypothesis: AUC_sf≥0.65 on pairs differing in ortho-pair presence.
- Experiment: SMARTS c(O[CH3]):c[OH], per-polarity LLR; minutes. Kill: AUC_sf<0.60.
- Novelty: stereo-free regiochemistry.
- Value/cost: Med; Low.

### E12 — Flavonoid A-ring diagnostic ions
- Source: Systematic Characterisation of the Fragmentation of Flavonoids Using High-Resolution Accurate Mass ESI-MS/MS; Jiang C, Gates PJ; Molecules 2024; https://pmc.ncbi.nlm.nih.gov/articles/PMC11596855/ (read: abstract)
- Core idea: in 30 flavonoids, m/z 153/167/151 diagnose ring A with 2×OH, with OH+OMe, and a flavanol with 2×OH. CH3• vs CH4 loss separates rhamnetin from isorhamnetin.
- CASMI signal: presence of the predicted retro-Diels–Alder A-ring ion (RDKit C-ring cut), plus the CH4/CH3• ratio.
- Hypothesis: AUC_sf≥0.70 on pairs placing OH/OMe differently on rings A/B.
- Experiment: core SMARTS→ion m/z→LLR on train flavonoids; minutes. Kill: AUC_sf<0.65.
- Novelty: weights RDA ions as diagnostic.
- Value/cost: Med; Low.

### E13 — Glycosylation site from radical aglycone
- Source: Study of the collision-induced radical cleavage of flavonoid glycosides using negative ESI tandem quadrupole MS; Hvattum E, Ekeberg D; J Mass Spectrom 2003; https://pubmed.ncbi.nlm.nih.gov/12526005/ (read: abstract)
- Core idea: O-glycosides cleave homolytically ([Y0−H]−•) or heterolytically (Y0−). The radical share in flavonol 3-O-glycosides rises with B-ring OH; flavanone 7-O-glycosides give none.
- CASMI signal: R = I([Y0−H]−•)/I(Y0−) vs sugar position (3-O/7-O/4′-O), aglycone subclass and B-ring OH.
- Hypothesis: AUC_sf≥0.70 on pairs differing in sugar position.
- Experiment: position SMARTS, P(R|class) on train; minutes. Kill: <10 bench molecules.
- Novelty: a regio-rule from radical vs heterolytic cleavage.
- Value/cost: Med–High; Low.

### E14 — Interglycosidic linkage
- Source: Structure characterization of flavonoid O-diglycosides by positive and negative nano-ESI ion trap MS; Cuyckens F et al.; J Mass Spectrom 2001; https://pubmed.ncbi.nlm.nih.gov/11747116/ (read: abstract)
- Core idea: negative mode clearly separates rutinosides (1→6) from neohesperidosides (1→2), which give extra ions.
- CASMI signal: the candidate's linkage class vs an L1-logistic over neutral-loss bins and Y1/Y0 ratios from train diglycosides.
- Hypothesis: AUC_sf≥0.70 on linkage isomers (hesperidin vs neohesperidin).
- Experiment: SMARTS for Glc C6–O vs C2–O, per polarity; <1 CPU-h. Kill: <10 applicable pairs.
- Novelty: sugar-linkage regiochemistry.
- Value/cost: Med; Low.

### E15 — C- vs O-glycosides
- Source: Evaluation of quadrupole time-of-flight tandem MS and ion-trap multiple-stage MS for the differentiation of C-glycosidic flavonoid isomers; Waridel P et al.; J Chromatogr A 2001; https://doi.org/10.1016/S0021-9673(01)00806-8 (read: abstract)
- Core idea: CID separates C-glycosidic isomers; 6-C and 8-C differ in their [M+H−120]+ (0,2X+) product spectra.
- CASMI signal: cross-ring losses (−120.0423, −90.0317) vs glycosidic losses (−162.0528, −146.0579) decide C vs O linkage.
- Hypothesis: AUC_sf≥0.85 on C/O pairs (vitexin vs apigenin-7-O-glucoside).
- Experiment: aryl–C vs aryl–O anomeric SMARTS, LLR on train; minutes. Kill: AUC_sf<0.75.
- Novelty: cross-ring logic that bond-cut scoring ignores.
- Value/cost: Med–High; Low.

### E16 — 4-acyl quinic esters
- Source: Hierarchical Scheme for LC-MSn Identification of Chlorogenic Acids; Clifford MN et al.; J Agric Food Chem 2003; https://doi.org/10.1021/jf026187q (read: full)
- Core idea: 4-acyl chlorogenic acids give an MS2 base peak at m/z 173; 3-CQA and 5-acyl give 191. 3- and 5-CQA differ at m/z 179 (49% vs 5%) but share an InChIKey14, so that difference does not matter.
- CASMI signal: acyl position vs I(173.0455)/I(191.0561). Works for di-acyl too (in 2D, 3,4 ≡ 4,5 ≠ 3,5).
- Hypothesis: AUC_sf≥0.85 on 4-acyl vs 3/5-acyl pairs.
- Experiment: quinic SMARTS position map, P(ratio|class) on train; minutes. Kill: <5 applicable molecules.
- Novelty: a specific regio-rule.
- Value/cost: Low–Med; Low.

### E17 — Sulfate type
- Source: Identification of sulfation sites of metabolites and prediction of the compounds' biological effects; Yi L et al.; Anal Bioanal Chem 2006; https://pmc.ncbi.nlm.nih.gov/articles/PMC1592252/ (read: full)
- Core idea: −80→aryl/enol sulfate; m/z 96→benzylic/allylic; 97>96→alkyl; only 80→sulfamate. 31/32 correct.
- CASMI signal: sulfate-class SMARTS vs ions 79.957, 95.952, 96.960 and [M−H−79.957]−.
- Hypothesis: AUC_sf≥0.80 on pairs differing in sulfate class.
- Experiment: SMARTS + LLR on train S-spectra; minutes. Kill: <5 S-containing bench molecules.
- Novelty: not yet tried.
- Value/cost: Low; Low.

### E18 — Lipid sn-position
- Source: Separation and quantification of sn-1 and sn-2 fatty acid positional isomers in phosphatidylcholine by RPLC-ESIMS/MS; Nakanishi H et al.; J Biochem 2010; https://pubmed.ncbi.nlm.nih.gov/19880374/ (read: abstract)
- Core idea: PC sn-isomers were identified from lyso-PC-related fragments and fatty acids in negative-mode MS/MS.
- CASMI signal: the candidate's sn-1/sn-2 chain map vs observed carboxylate and lyso ratios (direction learned on train).
- Hypothesis: AUC_sf≥0.70 on sn-swapped pairs; ≥0.90 on chain-composition isomers.
- Experiment: glycerol SMARTS, per-chain carboxylate m/z, LLR; minutes. Kill: <10 lipid molecules.
- Novelty: fingerprints lack sn-position.
- Value/cost: Low–Med; Low.

### E19 — Hydrogen-rearrangement rules
- Source: Hydrogen Rearrangement Rules: Computational MS/MS Fragmentation and Structure Elucidation Using MS-FINDER Software; Tsugawa H et al.; Anal Chem 2016; https://doi.org/10.1021/acs.analchem.6b00770 (read: abstract)
- Core idea: nine hydrogen-rearrangement (HR) rules extend the even-electron rule. 78.4% of 18,506 MassBank fragments were (semi-)resolved; the correct isomer was in the top 3 in 82.1%.
- CASMI signal: intensity share explained with HR-allowed H-shifts (or the MS-FINDER score).
- Hypothesis: AUC_sf≥0.58; ρ with MetFrag<0.7.
- Experiment: HR filter in the bond-cut engine; ~1 CPU-day. Kill: ρ>0.85.
- Novelty: constrains explanations rather than adding weights or cuts.
- Value/cost: Med; Med.

### E20 — ML bond-dissociation energies
- Source: Prediction of organic homolytic bond dissociation enthalpies at near chemical accuracy with sub-second computational cost; St. John PC et al.; Nat Commun 2020; https://doi.org/10.1038/s41467-020-16201-z (read: abstract)
- Core idea: the ALFABET GNN is trained on 290,664 DFT bond-dissociation energies (BDEs) from 42,577 molecules; MAE ≈0.58 kcal/mol (preprint).
- CASMI signal: the candidate's lowest BDE among bonds releasing each observed radical (E09). BonDNet (Chem Sci 2021) handles charged ions.
- Hypothesis: the answers' lowest BDE is ≥3 kcal/mol below the decoys'; AUC_sf≥0.60.
- Experiment: ALFABET on candidates (~1 GPU-h), then LLR. Kill: AUC_sf<0.56.
- Novelty: QM-trained thermochemistry.
- Value/cost: Low–Med; Med.

### E21 — Network propagation across queries
- Source: Propagating annotations of molecular networks using in silico fragmentation; da Silva RR et al.; PLoS Comput Biol 2018; https://doi.org/10.1371/journal.pcbi.1006089 (read: abstract)
- Core idea: in silico tools rank molecules individually. NAP re-ranks candidates by network consensus (topology + neighbours' structural similarity).
- CASMI signal: spectral network over test molecules (modified cosine ≥0.7, any Δm). Score = Σ_j w_ij·max_k sim(c, c_jk)·p_base(c_jk), seeded with class-1 hits.
- Hypothesis: ≥30% of molecules networked; ΔMRR≥+0.005.
- Experiment: network on the bench (grouped like extracts if possible); <2 CPU-h. Kill: <15% networked. Confirm on LB.
- Novelty: propagation across queries rather than from library analogs.
- Value/cost: Med–High; Low.

### E22 — Taxonomic co-occurrence
- Source: Taxonomically Informed Scoring Enhances Confidence in Natural Products Annotation; Rutz A et al.; Front Plant Sci 2019; https://doi.org/10.3389/fpls.2019.01329 (read: abstract)
- Core idea: taxonomic-proximity weighting raised F1 1.5–7-fold (ISDB-DNP, MS-Finder, Sirius). LOTUS (eLife 2022) holds >750,000 structure–organism pairs.
- CASMI signal: latent family distribution T from confident test molecules (leave-one-out). Score = log Σ_f T(f)·1[candidate or a Tanimoto≥0.8 neighbour occurs in f].
- Hypothesis: if T is concentrated, ΔMRR≥+0.004.
- Experiment: map LOTUS InChIKey14s to families; T on bench and test; <2 CPU-h. Kill: T ≈ background.
- Novelty: joint inference across molecules.
- Value/cost: Med (uncertain); Low.

### E23 — CLM sampling prior
- Source: A deep generative model enables automated structure elucidation of novel psychoactive substances; Skinnider MA et al.; Nat Mach Intell 2021; https://doi.org/10.1038/s42256-021-00407-x (read: abstract)
- Core idea: how often a chemical language model samples a structure acts as a structural prior. Top-1 51%; top-10 72% (mass only) or 86% (with MS/MS).
- CASMI signal: LSTM on COCONUT+LOTUS minus validation/test InChIKey14s. Mean log-likelihood over 10 SMILES, z-scored within formula.
- Hypothesis: AUC_sf≥0.60; ρ with popularity/NP-likeness<0.5.
- Experiment: LSTM (~3–4 T4-h), then score ~30k candidates. Kill: the gain vanishes when the answers' Tanimoto≥0.9 neighbours are excluded.
- Novelty: NP generative density, distinct from NP-likeness.
- Value/cost: Med; Med.

### E24 — Biosynthetic positional substituent prior
- Source: Substituents of life: The most common substituent patterns present in natural products; Ertl P, Schuhmann T; ChemRxiv 2021; https://chemrxiv.org/engage/chemrxiv/article-details/615b4206a3d2c9046bcbafd5 (read: abstract)
- Core idea: NP substituents are O-dominated, complex and stereo-rich. Synthetic ones carry N, S, halogens and heteroaromatics.
- CASMI signal: Σ log P(substituent|ring system, canonical position) from LOTUS/COCONUT, leave-structure-out, centred within formula.
- Hypothesis: AUC_sf≥0.62 on regioisomers sharing a scaffold; ΔMRR≥+0.003.
- Experiment: RDKit ring systems + symmetry-aware ranks over ~400k NPs; ~2 CPU-h. Kill: AUC_sf<0.55.
- Novelty: position-conditional, unlike NP-likeness or popularity.
- Value/cost: Med–High; Low.

## Ranked shortlist (best 8)
1. **E21** — cheap and broad; targets scaffold-level errors (median Tanimoto 0.48).
2. **E24** — broad and leak-guarded; extends to classes 2/3.
3. **E02 (+E01, E03)** — a new physical channel in one script.
4. **E15** — a large-margin glycoside rule.
5. **E13 (+E14)** — glycosylation site and linkage.
6. **E07** — covers 3 of the 10 adduct types.
7. **E09 (+E10, E11)** — one odd-electron annotator.
8. **E23** — run after E24 to measure overlap.

Also verified: Hunter & Lias 1998, NPClassifier, LOTUS, BioNavi-NP, MINEs, QCxMS, MS2Quant.
