# Domain D — IR/ML methodology → new CASMI signals (22 verified sources)

**Bench** (implicit in every experiment) = grouped 5-fold CV over validation molecules on the base top-60, paired-bootstrap ΔMRR@25, rescues/losses, calibration. Thresholds are our proposals. Citations verified by search/fetch; "read: full" = method sections read.

### D01 — LambdaMART with ΔRR lambdas
- Source: From RankNet to LambdaRank to LambdaMART: An Overview; Burges; Microsoft Research MSR-TR-2010-82, 2010; https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf (read: full)
- Core idea: pair gradients scaled by the metric change from swapping the pair; the report notes MRR can replace |ΔNDCG|.
- CASMI signal/procedure: top-60 re-ranker, custom LightGBM objective λ = σ(s_j−s_a)·|1/r_a−1/r_j| (a = answer), molecules as groups, current features.
- Hypothesis: ΔMRR ≥ +0.008 vs the pointwise class-weighted ranker.
- Experiment: ~40-line numpy objective, 5 seeds, <2 h CPU. Kill: < +0.003 or CI ∋ 0.
- Novelty vs tried list: all current rankers are pointwise.
- Value/cost: High; Low.

### D02 — Softmax cross-entropy (ListNet)
- Source: An Analysis of the Softmax Cross Entropy Loss for Learning-to-Rank with Binary Relevance; Bruch et al.; ICTIR 2019; https://research.google/pubs/pub48321/ (read: abstract)
- Core idea: with binary labels, listwise softmax cross-entropy bounds MRR and NDCG.
- CASMI signal/procedure: one answer per molecule ⇒ softmax CE over top-60 is the multinomial MLE; within-list p_c feed expected-MRR sorting and merges (D05, D06).
- Hypothesis: ΔMRR ≥ +0.005 vs pointwise; top-1 ECE ≤ 0.03.
- Experiment: custom objective g = p−y, h = p(1−p); reliability diagram. Kill: no MRR or ECE gain.
- Novelty vs tried list: merges currently lack calibrated list probabilities.
- Value/cost: High; Low.

### D03 — Risk-sensitive LTR
- Source: Robust Ranking Models via Risk-Sensitive Optimization; Wang, Bennett, Collins-Thompson; SIGIR 2012; http://www.cs.cmu.edu/~pbennett/papers/wang-et-al-sigir-2012.pdf (read: full)
- Core idea: LambdaMART on T = Reward − (1+α)·Risk, per-query wins/losses vs a baseline ranking.
- CASMI signal/procedure: baseline = base list; in D01, scale a molecule's lambdas by (1+α) while its RR < base RR — learned leader protection.
- Hypothesis: some α ∈ {1,3,5} cuts losses ≥30% keeping ≥80% of the α=0 gain.
- Experiment: 5-line change to D01; α sweep; rescue/loss curve. Kill: dominated by D01 + D16 threshold.
- Novelty vs tried list: optimizes what the hand rules approximate.
- Value/cost: Med; Low.

### D04 — Isomer hard-negative mining
- Source: Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval; Xiong et al.; ICLR 2021; https://arxiv.org/abs/2007.00808 (read: abstract)
- Core idea: negatives from the current model's global top retrievals (refreshed index), not easy in-batch ones.
- CASMI signal/procedure: isomer specialist trained only on (answer, same-formula candidate ranked ≥ answer), re-mined each round; re-orders top-10 candidates sharing the top-1 formula.
- Hypothesis: ΔMRR ≥ +0.01; rescues/losses ≥ 1.5.
- Experiment: LightGBM lambdarank grouped by (molecule, formula); 3 mining rounds. Kill: < +0.003.
- Novelty vs tried list: no isomer-only loss; panels mix easy negatives.
- Value/cost: High; Low–Med.

### D05 — Contextual temperature + "none" logit
- Source: On Calibration of Modern Neural Networks; Guo et al.; ICML 2017; https://arxiv.org/abs/1706.04599 (read: abstract)
- Core idea: one temperature on logits (single-parameter Platt) calibrates surprisingly well.
- CASMI signal/procedure: p = softmax([s_c/T(x)], b(x)); log T and null logit b linear in n_spectra, adduct, polarity, mass, gate score ⇒ absolute P(answer = c) and P(absent), comparable across sources.
- Hypothesis: answer NLL −10% vs global T; PubChem placement by p gives ΔMRR ≥ +0.005 vs fixed slots.
- Experiment: L-BFGS in-fold; per-class reliability. Kill: NLL gain < 3%.
- Novelty vs tried list: probability-consistent merging instead of slots.
- Value/cost: High; Low.

### D06 — ProbFuse source interleaving
- Source: ProbFuse: A Probabilistic Approach to Data Fusion; Lillis et al.; SIGIR 2006; https://arxiv.org/abs/1409.8518 (read: full)
- Core idea: segment each input list; learn P(relevant | segment k, system m) on training queries; fuse by Σ_m P(d_k|m)/k.
- CASMI signal/procedure: learn P(answer in segment k of source s | gate bin) for main pool, PubChem tier, generated list; divide by segment size; interleave by it (replaces slots 2,4,6,8,10).
- Hypothesis: ΔMRR ≥ +0.006 vs the best fixed-slot scheme.
- Experiment: segments {1,2,3,4–5,6–10,11–25}, 3–5 gate bins, in-fold tables. Kill: < +0.002.
- Novelty vs tried list: data-driven, gate-conditioned slots; no training.
- Value/cost: High; Low.

### D07 — EM test-prior re-estimation
- Source: Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure; Saerens, Latinne, Decaestecker; Neural Computation 14(1), 2002; https://doi.org/10.1162/089976602753284446 (read: full)
- Core idea: EM alternates prior-reweighted posteriors and prior = mean posterior on unlabeled data (class-conditional densities fixed).
- CASMI signal/procedure: calibrated P(class 1/2/3 | molecule features); EM over the 400 test molecules; adjusted posteriors weight sources in D05/D06.
- Hypothesis: on resampled pseudo-tests, priors within ±0.05; ≥50% of MRR lost to wrong priors regained.
- Experiment: resample validation to mixes (e.g., 16/40/44, 16/65/19); fixed vs EM priors. Kill: prior error > 0.08.
- Novelty vs tried list: estimated, not hand-widened, priors.
- Value/cost: Med; Low.

### D08 — Bayes-fuse rank LLRs
- Source: Models for Metasearch; Aslam, Montague; SIGIR 2001; https://www.ccs.neu.edu/home/jaa/CSG339.06F/resources/borda_metas.pdf (read: full)
- Core idea: naive-Bayes fusion Σ_i log[Pr(r_i|rel)/Pr(r_i|irr)], rank likelihoods learned from training data; ranks only.
- CASMI signal/procedure: binned rank-LLR tables per channel (library, analog, fragmentation, fingerprint, ICEBERG, GLACIER, priors); their sum replaces z-sums and RRF.
- Hypothesis: ΔMRR ≥ +0.005 vs current fusion; learned exponents (weighted product-of-experts) add ≥ +0.002.
- Experiment: in-fold tables, isotonic smoothing. Kill: below RRF.
- Novelty vs tried list: learned rank likelihoods vs fixed 1/(k+r).
- Value/cost: Med; Low.

### D09 — Overlap-anchored score mapping
- Source: A Semisupervised Learning Method to Merge Search Engine Results; Si, Callan; ACM TOIS 21(4), 2003; https://doi.org/10.1145/944012.944017 (read: abstract)
- Core idea: documents scored both by their source and by a reference train a regression that normalizes the remaining scores.
- CASMI signal/procedure: per molecule, candidates in both main pool and PubChem tier give (s_pub, s_main) pairs; a robust linear map (global if <3 pairs) puts PubChem-only candidates on the main scale.
- Hypothesis: ΔMRR ≥ +0.004 vs fixed slots on molecules with ≥3 overlaps.
- Experiment: Huber regression + empirical-Bayes shrinkage. Kill: no gain on the overlap subset.
- Novelty vs tried list: per-molecule transductive calibration.
- Value/cost: Med; Low.

### D10 — EVT W-score normalization
- Source: Robust Fusion: Extreme Value Theory for Recognition Score Normalization; Scheirer et al.; ECCV 2010; https://doi.org/10.1007/978-3-642-15558-1_35 (read: abstract)
- Core idea: top non-match scores follow EVT, so a Weibull tail fit normalizes scores without assuming match/non-match distributions.
- CASMI signal/procedure: per molecule×channel, Weibull fit on ranks 2–20; w_c = CDF(s_c); fuse Σw; w(top-1) = meta-recognition confidence for the gate.
- Hypothesis: W-sum beats z-sum by ≥ +0.004; w(top-1) adds gate ΔAUC ≥ 0.02.
- Experiment: scipy weibull_min per (molecule, channel), minutes on CPU. Kill: both missed.
- Novelty vs tried list: per-molecule tail normalization vs global z-scores.
- Value/cost: Med; Low.

### D11 — LambdaMerge gated merging
- Source: LambdaMerge: Merging the Results of Query Reformulations; Sheldon et al.; WSDM 2011; https://www.microsoft.com/en-us/research/wp-content/uploads/2011/02/SheldonSSC-LambdaMerge-wsdm11.pdf (read: full)
- Core idea: s_d = Σ_k α_k f(x_d^(k)), α = softmax of list-level gating features (score mean/std/skew, clarity, overlap@N), trained with LambdaRank.
- CASMI signal/procedure: lists = main pool, PubChem tier, generated; gate on score moments, overlap@10, gate score, adduct, polarity, n_spectra, mass (soft mixture-of-experts).
- Hypothesis: ΔMRR ≥ +0.008 vs fixed slots + RRF.
- Experiment: PyTorch 2-layer f, linear gate, ΔRR lambdas; CPU hours. Kill: ≤ D06.
- Novelty vs tried list: soft metric-trained gate (hard view selector hurt).
- Value/cost: High; Med.

### D12 — Structural clarity (QPP)
- Source: Predicting Query Performance; Cronen-Townsend, Zhou, Croft; SIGIR 2002; https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=250 (read: full)
- Core idea: clarity = KL(query model from top-ranked documents ‖ collection model); correlates positively with average precision.
- CASMI signal/procedure: KL between the score-weighted substructure-bit (or NP-class) distribution of the top-10 and that of all same-formula pool candidates.
- Hypothesis: +0.03 AUC for the in-pool gate (0.627) and for top-1-correct prediction.
- Experiment: Morgan/MACCS bits, Laplace smoothing; gate GBDT ± feature; bootstrap AUC. Kill: ΔAUC < 0.015.
- Novelty vs tried list: content-based, not score-based, confidence.
- Value/cost: Med; Low.

### D13 — Jensen–Shannon view disagreement
- Source: Query Hardness Estimation Using Jensen-Shannon Divergence Among Multiple Scoring Functions; Aslam, Pavlu; ECIR 2007; https://www.ccs.neu.edu/home/vip/study/publications_files/submitted_1.pdf (read: full)
- Core idea: map each engine's ranking to a distribution with AP-implied rank weights; their JS divergence predicts hardness.
- CASMI signal/procedure: JSD across channel rankings and across per-spectrum rankings (adduct/energy views).
- Hypothesis: +0.03 AUC for top-1 correctness beyond top-1/top-2 gap and ensemble variance.
- Experiment: paper's weights, cutoff 25; partial correlation and AUC. Kill: partial r < 0.1.
- Novelty vs tried list: heterogeneous-view agreement, not same-model variance.
- Value/cost: Med; Low.

### D14 — Energy score for in-pool gating
- Source: Energy-based Out-of-distribution Detection; Liu et al.; NeurIPS 2020; https://arxiv.org/abs/2010.03759 (read: abstract + definitions)
- Core idea: E(x) = −T·logΣ_i exp(f_i/T) aligns with input density and is less overconfident than max softmax.
- CASMI signal/procedure: log-sum-exp of raw candidate margins and Σ_c calibrated pointwise p_c (expected answers in pool) as gate features; max-probability discards absolute fit.
- Hypothesis: gate AUC 0.627 → ≥ 0.66.
- Experiment: from existing margins; then feed D05/D06. Kill: ΔAUC < 0.015.
- Novelty vs tried list: absolute-fit signal, unused so far.
- Value/cost: Med; Low.

### D15 — Conformal p-values + BH routing
- Source: Testing for Outliers with Conformal p-values; Bates et al.; Annals of Statistics 51(1), 2023; https://arxiv.org/abs/2104.08279 (read: abstract + §1–2)
- Core idea: conformal p-values against inlier calibration data are PRDS, so Benjamini–Hochberg controls FDR across test points.
- CASMI signal/procedure: inliers = validation molecules with answer in pool; score = gate/energy; BH (q≈0.2) over test molecules selects where PubChem/generated candidates are promoted.
- Hypothesis: at equal intervention count, ΔMRR ≥ +0.004 with fewer losses than the crude gate.
- Experiment: calibration/test split inside folds. Kill: no gain at matched coverage.
- Novelty vs tried list: error-controlled batch routing.
- Value/cost: Med; Low.

### D16 — Conformal risk control
- Source: Conformal Risk Control; Angelopoulos et al.; ICLR 2024; https://arxiv.org/abs/2208.02814 (read: full)
- Core idea: λ̂ = inf{λ: n/(n+1)·R̂_n(λ) + B/(n+1) ≤ α} gives E[L(λ̂)] ≤ α for bounded losses non-increasing in λ (exchangeable data).
- CASMI signal/procedure: interventions (re-ranker override, PubChem promotion) fire only when confidence > λ; L_i(λ) = max(0, RR_base − RR_new); α = 0.005–0.01.
- Hypothesis: ΔMRR within 0.003 of hand-tuned thresholds, with ≥25% fewer losses and lower fold variance.
- Experiment: 200 random calibration splits. Kill: guarantee violated or cost > 0.005.
- Novelty vs tried list: replaces leader-protection/guard tuning.
- Value/cost: Med; Low.

### D17 — Importance-weighted CV
- Source: Covariate Shift Adaptation by Importance Weighted Cross Validation; Sugiyama, Krauledat, Müller; JMLR 8, 2007; https://jmlr.org/papers/v8/sugiyama07a.html (read: abstract)
- Core idea: under covariate shift plain CV is biased; weighting losses by p_test(x)/p_train(x) restores unbiasedness.
- CASMI signal/procedure: domain classifier (validation vs unlabeled test molecules) on metadata + QPP features ⇒ weights for model selection and training.
- Hypothesis: IW-CV ranks past submissions closer to public LB (Spearman +0.15 vs plain CV).
- Experiment: archived variants with known LB; clipped weights; report ESS. Kill: ESS < 30% or no gain.
- Novelty vs tried list: no test-distribution weighting yet.
- Value/cost: Med; Low.

### D18 — kNN-LM interpolation
- Source: Generalization through Memorization: Nearest Neighbor Language Models; Khandelwal et al.; ICLR 2020; https://arxiv.org/abs/1911.00172 (read: abstract + equations)
- Core idea: p = λ·p_kNN + (1−λ)·p_model, p_kNN ∝ Σ exp(−d) over neighbours with that target; λ tuned on validation; datastore swappable.
- CASMI signal/procedure: k nearest train(+validation) molecules by spectral similarity; p_kNN(c) ∝ Σ_j exp(−d_j/τ)·Tanimoto(c, y_j)^γ; λ depends on nearest distance; mix with D02 probabilities.
- Hypothesis: ΔMRR ≥ +0.004, concentrated in classes 1/2 with close analogs.
- Experiment: reuse library-search neighbours; fit τ, γ, λ in-fold. Kill: < +0.002.
- Novelty vs tried list: distance-adaptive mixing, not a GBDT analog feature.
- Value/cost: Med; Med.

### D19 — Deep Sets over spectra
- Source: Deep Sets; Zaheer et al.; NeurIPS 2017; https://arxiv.org/abs/1703.06114 (read: abstract)
- Core idea: permutation-invariant functions decompose as ρ(Σφ(x)); a set architecture follows.
- CASMI signal/procedure: per candidate, φ on per-spectrum evidence (fragment explanation, forward-model cosine, CE, adduct), sum/attention pooling, ρ → score; softmax-CE training.
- Hypothesis: ΔMRR ≥ +0.005 on molecules with ≥4 spectra vs max/mean aggregation.
- Experiment: small PyTorch MLP on CPU; stratify by n_spectra. Kill: no gain in that stratum.
- Novelty vs tried list: learned vs hand-crafted aggregation.
- Value/cost: Med; Med.

### D20 — Test-set label propagation
- Source: Learning with Local and Global Consistency; Zhou et al.; NIPS 2003; https://papers.nips.cc/paper/2506-learning-with-local-and-global-consistency (read: abstract)
- Core idea: points iteratively spread label information to graph neighbours until a globally stable state.
- CASMI signal/procedure: graph over test molecules (spectral similarity, same polarity); Y_i = Σ_c p_i(c)·fp(c); F ← αSF + (1−α)Y; re-score candidates by cos(fp(c), F_i).
- Hypothesis: ΔMRR ≥ +0.005 on molecules with a neighbour ≥0.7 similar; ≈0 elsewhere.
- Experiment: each validation fold is the unlabeled set; tune α, β in-fold. Kill: no gain on the connected subset.
- Novelty vs tried list: test-to-test transduction; analog propagation is train-to-test.
- Value/cost: Med; Low.

### D21 — Expected-metric ranking vs diversity
- Source: Less is More: Probabilistic Models for Retrieving Fewer Relevant Documents; Chen, Karger; SIGIR 2006; https://doi.org/10.1145/1148170.1148245 (read: full)
- Core idea: optimize the expected metric; for first-relevant metrics (RR, 1-call) the greedy rule conditions on earlier picks being wrong, which diversifies.
- CASMI signal/procedure: with one answer and calibrated marginals this equals sorting by p, so isomer hedging helps only if scores double-count structural families; compare Tanimoto-MMR on base scores vs D02/D05 probabilities.
- Hypothesis: MMR gains ≥ +0.003 on base scores but |Δ| < 0.002 on calibrated probabilities.
- Experiment: MMR on top-25, λ grid. Kill: gain survives calibration (then add family normalization).
- Novelty vs tried list: settles "hedge the top 3" cheaply.
- Value/cost: Low–Med; Low.

### D22 — PU natural-product prior
- Source: Learning Classifiers from Only Positive and Unlabeled Data; Elkan, Noto; KDD 2008; https://www.aminer.cn/pub/53e9b009b7602d9703a647cb/learning-classifiers-from-only-positive-and-unlabeled-data (read: abstract)
- Core idea: if labeled positives are a random sample of positives, positive-vs-unlabeled classifier probabilities differ from true ones by a constant factor.
- CASMI signal/procedure: positives = COCONUT structures; unlabeled = PubChem candidates over all formula windows; fingerprint GBDT, rescaled ⇒ P(NP | structure) prior for the PubChem tier.
- Hypothesis: within-list AUC ≥ 0.65 for class-2 PubChem answers vs their PubChem isomers; ΔMRR ≥ +0.003.
- Experiment: Morgan counts + descriptors; within-list AUC, then add as feature. Kill: AUC < 0.6.
- Novelty vs tried list: calibrated NP prior inside the PubChem tier.
- Value/cost: Med; Low.

## Ranked shortlist (best 8)
1. **D06** — replaces fixed slots, no training.
2. **D02** — calibrated probabilities that D05/D06/D21 need.
3. **D04** — targets the 98% isomer failure mode.
4. **D01** — objective swap on current features.
5. **D05** — one probability scale across sources.
6. **D14** — cheapest attack on gate AUC 0.627.
7. **D11** — learned gated merge if D06 shows headroom.
8. **D16** — thresholds robust to ±0.016 LB noise.

Runners-up: D12, D13, D07, D08.
