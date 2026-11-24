# Internal history map: CASMI 2026 (state 2026-11-24 16:20 UTC)

Sources: docs/HISTORIAL_EXPERIMENTOS.md, docs/TRASPASO_20261111.md, docs/DIEZ_RUTAS_SENAL_20261116.txt, docs/ESTRATEGIA_INVESTIGACION.txt, experiments/STATUS.txt (lines 700–900 plus greps), research/review_20261123/{INVENTARIO_GANANCIAS_PEQUENAS,FORO}.md, research/claude_analisis_plata_20261106/INFORME.md, research/review_20261120/INFORME.md, research/review_20261116/INFORME.txt, the RESULTS/PROTOCOL files of each experiment named below, Codex's r10b_external_np_0501 and codex_runpod_0501 (read-only), and the memory notes. I checked the leaderboard (LB) ledger live with a read-only `kaggle competitions submissions` call at 16:16 UTC.

**Own LB ledger (verified):**
- exp_000: 0.231.
- E7 (generated candidates inserted at ranks ≥6): 0.228 against a 0.230 control (56840630).
- E9 parsimony: 0.393 against the E10 control at 0.390 (56842042 / 56860334). E11: 0.387.
- Copies of public notebooks: 0.479 and 0.480 (57962347 / 57965262).
- Entries with blank descriptions: 0.456 (20-Oct); 0.483 twice and 0.487 (9-Nov); 0.488 (13-Nov). These are probably public copies (not verified).
- The 22–24 Nov pairs are in the table below.
- GEN-INSERT 58833337 was still PENDING at 16:16 UTC.

## 1. Signal families tried

| Family | What it does | Where measured | Local effect (CI95) | LB (ref) | Verdict, most likely reason |
|---|---|---|---|---|---|
| Own-model rerankers R1–R52 (CE order, peak evidence, R8 physics, R28 isomer contrastive, R32–R36 pretrained encoder, R44–R51 multiview) | Own heads add evidence to candidates | Closed or dev panels; R10 (0.479 lists) | Large on closed/dev panels (R28 MRR .758→.789; R34 +0.141; R1B +0.014). On the strong base: R10 +0.0028; R30 +0.0023 [−0.005,+0.010]; R37 +0.0062 [−0.0006,+0.0135]; R39 +0.0005; R48 +0.0031 [−0.013,+0.014]; R49 −0.0068; R59B −0.0073 | — | Retired by Arturo on 11-Nov. The components were weaker than the public scorers (.494 vs .634 on timsTOF), and the strong base absorbs their gains |
| LLM blind analyst R16–R20 + 6-Nov class-3 panel; teacher–student R23 | Chemical reasoning per case | Closed catalogue; 26 R10 cases | R20: 170 vs 137 top-1, with the answer in the catalogue by construction. 6-Nov: MRR 0.33 vs 0.18 (n=26); flagged "class 3" in 14/14 true cases with 3/12 false alarms. R23: 98→93 | — | Cannot run offline. R23 damaged a strong base |
| Open PubChem retrieval R53–R60, R19 | Widen the pool | R10 | Coverage 340→379/512, but R59B −0.0073; R19 negative | Public arm: PubChem without the documentation prior cost −0.035 | Widening without a discriminator dilutes the list |
| Class-3 generation: R67–R70 repairs, R77/R78 analog edits, CONJ-AA (6-Nov), SL01–SL05, 17-Nov TS03/TG01/TG02/TC01/TC02/PJ01 | Edit known parents or analogs into absent structures | R10 conjugates; 186 conditional queries; 301 development queries | R67B +1/12; R69 did not replicate. R78 rescued 0/19, and 17 of those 19 were never generated. CONJ-AA reached 11/16, and 4/16 after its gate; SL01 gave 0 new firsts. TG01 found 81/186, but only on queries with an editable analog (186 of 5,031 held-out). TG02 2/301, TC02 3/301, 0 new beyond V589's 297/301. TS03's learned relation lost to cosine (132 vs 146 hit@5). PJ01: data NO_PASS | E7 −0.002 (old base) | Generators hit only where a close analog exists, which is where the base already succeeds |
| Other mechanisms from 16–17 Nov: E04 CE trajectory, E05 charge correspondence, E06 detectability, E07 timsTOF translation, E09-C MSn, E10 physics, ISO01/02 isotopes | Different observables | Census scale | E09-C: edges 21 vs bag 23 firsts (NO_PASS). ISO02: 29 discriminating pairs, below the 50 required. E04/E05/E06/E07 closed on 2–12 cases. E10 (QCxMS2) never benchmarked | — | n too small. None reached a learning test |
| V589-era layers R80–R94 | Polarity correction, adduct promotion, CE variants, popularity tail (R93), external-library cosine (R94) | 199 reserve queries; 136 new | Polarity 3 won / 18 lost; adducts 3/24; R93 +0.0013; R94 cos≥0.90 +0.0147 [+0.0037,+0.0294] (4/0) | Not submitted. Public arm: cosine 0.85→0.80 gave +0.006, the opposite direction | Local panels contradicted the public LB |
| COL-SIGNALS (20–21 Nov) | Adduct pattern, BPI, energy/survival and isotopes, as likelihoods or as scorer inputs | 28k enveda-180 + NP-250; fold-safe FPNet panel (n=207); Kaggle K1 | Kit+all four on e180: +0.054 [+0.050,+0.058]. On the NP panel vs FPNet: pattern +0.001 [−0.019,+0.021]. BPI as a scorer input on NP: −0.175 and −0.155. Isotopes: 0 | — (the public APRIOR ≈ our PATTERN: +0.003 on LB) | Signal is real but only in domain (synthetic chemistry) |
| PM-HR exact-mass scorer | 0.01-Da MLP → Morgan-4096, listwise loss with 127 rivals; third neural member at weights 1/1/4 | NP panel; R10 lists | vs fold-safe FPNet +0.074 [+0.032,+0.115]; vs real A+B +0.015 [−0.010,+0.040]; R10 +0.0122 [+0.0066,+0.0182] (68 up / 30 down) | −0.014 (58737111 vs 58737122); −0.015 (58748178 vs 58748075); 0.490 on raw 0.501 (58739187); freer leader −0.053 (58739183) | No real NP edge over A+B. At weight 4/6 it also drove the fragment-check gate, the final layer and some leaders |
| EPRIOR | Forward model structure→(CE response, shape, BPI, adduct ratio/pattern) that reranks ranks 2–25 with the leader fixed | enveda-180 bench (n=15,821) | +0.0178 [+0.0167,+0.0189]. E7 test: keeps only 14% of the gain in the unseen NP-like band (+0.0030 [−0.0013,+0.0072]) | −0.013 (58740636 vs 58737122) | Trained only on synthetic chemistry. E7 had predicted the failure |
| DOC-PRIOR (DOCLEAD + TIER-DOC); TAXO-P20 | PubChem documentation takes the leader under protections; PubChem documentation in the tail; LOTUS genus co-occurrence | Panel n=207; R10; P21 bank (23,393) | Panel ceiling +0.14 [+0.11,+0.18]. R10 +0.014 [−0.000,+0.028] (24/13). Codex nested CV +0.016 [−0.002,+0.041]. P21: NP without public spectra +0.021, screening libraries −0.035. TAXO +0.11, but a random-family control gave +0.107 | −0.027 (58747983 vs 58739187) | Test answers are less documented than their rivals, and the panel inflates popularity about 7× (forum) |
| FM-TAIL; ICE-FT | ICEBERG tims_ft3 + pipeline GLACIER/ICEBERG reorder ranks 2–10 with the leader fixed; ICE-FT is our own mixed fine-tune | R10; 208 NP measured on timsTOF | R10 +0.012 [+0.008,+0.017] to +0.022. NP +0.005 to +0.008 (borderline). ICE-FT NP tail +0.0073 [+0.0006,+0.0143]; NP isomers 16% (MIST: 88%) | −0.003 (58756157 vs 58748075) | R10 tails were out of domain and badly ordered; the simulators are weak on NPs |
| APRIOR+ | Public adduct-pattern layer averaged with a model trained on pluskal_ms2 | NP-208 timsTOF; R10 | vs public APRIOR +0.0019 [−0.0013,+0.0060] (12/8); R10 +0.0001 | Never submitted | Tiny effect |
| MIST-VOTE (M050) | Fine-tuned public MIST spectrum→fingerprint; leader changes at margin 0.3 with Q2 protection of library leaders, plus a tail rerank | R10b 1,312 (222 NP); kit lists; R10 | R10b full +0.018 [+0.011,+0.026]; NP stratum −0.005 [−0.017,+0.008]; tail only +0.0076 [+0.0053,+0.0098]; without protection −0.016 | −0.012 (58800873 vs 58748075) | The voter alone gets 38% top-1, below the base's leaders. The benches have easier leaders than the test |
| FRIGID / GEN-INSERT | MIST fingerprint + leader formula → FRIGID, 32 samples → insert at rank 2 if Tanimoto ≥0.7; weak group only | R10b simulated class 3; timsTOF kit lists (E); 22 unseen NPs | Simulated class 3: +0.022 [+0.018,+0.026] (calibrated rule, τ 0.5). Where the answer is truly absent: 4/160 (2.5%). E: +0.009 (M050) / +0.017 (M). Unseen NPs: 1–3/22. Submitted weak-group rule on real lists: +0.0002 [−0.0007,+0.0016]; NP −0.0005 [−0.0015,0.0000] | Pending (58833337, vs public 0.509) | Hits mostly where the pipeline is already right. Hit rate falls with size: 14% below 25 heavy atoms, 3% at 30–40 |

## 2. Meta-lessons on measurement

1. **Only LB pairs have decided anything.**
   - Own layers on strong bases: 0 positive results in 7 LB pairs.
   - The only positive own LB delta ever is E9, +0.003, on the weak V29 base, inside the noise.
2. **Benches that misled:**
   - **R10** (GNPS Orbitrap, lists from the 0.479 base, no CE, 79% of answers only in PubChem) got the sign wrong for HR, for the frozen 0.465 list vs the final 0.479, for DOCLEAD and for FM-TAIL. Its 512-molecule subset also said +0.011 [+0.001,+0.022] for MIST.
   - **enveda-180 in-campaign benches** are synthetic chemistry (46 of 182,941 molecules in COCONUT); they misled on EPRIOR and HR.
   - **NP-250 and the panel (n=207)**: 86% of the molecules are in MassSpecGym, and popularity alone ranks the answer first in 67–69%. This inflates documentation priors and memorization (MIST's 0.77).
   - **Using a weak reference** (the fold-safe FPNet instead of A+B) inflated HR's gain about 5×.
   - **Kit lists and 0.479 lists** have weak leaders, which flips the sign of leader voters relative to 0.501 lists.
   - **R10b full panel**: MIST had the wrong sign.
3. **Simulating class 3 by removing the answer overstates.**
   - GEN-INSERT: 12.2% when the answer is removed, but 2.5% where it is truly absent.
   - TG01: 43.5% when conditional on an analog, but 0.7% on the full set.
   - The 6-Nov report had already warned this overestimates about 3×.
4. **Predictors that did work (all for failure):**
   - Chemistry-shift tests (E7; MIST-FT arm T, which forgot NPs).
   - Comparing against the real strong component (P13 against A+B).
   - Public ablation tables (alexchilton: more neural weight on the leader costs −0.020 to −0.047; FPNet retrains cost −0.007 to −0.024).
   - The forum's warning about popularity.
   - The sign of the R10b NP stratum (not significant).
5. **Statistical power:**
   - Public LB ≈130 molecules: one leader ≈0.008, one rank-2 hit ≈0.004. Rerun noise is ±0.002.
   - Public tail layers measured +0.001 to +0.003 each, and the whole tail is worth 0.034.
   - The R10b NP stratum (n=222, CI half-width ≈±0.012) contains only 8 absent answers. It can veto leader changes, but it cannot validate tail layers or class-3 insertions.
6. **Benches are much easier than the test.**
   - R10b: 61.7% correct leaders, 12.2% answers absent.
   - R10b NP stratum: MRR 0.80, 71% correct leaders, 3.6% absent.
   - LB: ≈46% correct leaders, ≈40% absent.
7. **"Leader fixed" holds only within a stage.**
   - Downstream extlib, UNIQ, NPX and E180X re-pick leaders: in the EPRIOR smoke run, 2 final leaders changed, and HR's weight leaked into leaders.
   - In the 0.509 base the virtual tier runs last.
8. **Operations limit the number of pairs:**
   - The hidden rerun takes ~5 h 20 min, and only 2 batch GPU sessions are allowed (run one at a time).
   - Datasets without versions block submission (HTTP 400), and a notebook is capped at 1 MiB.

## 3. Open threads

**Proposed but never run**
- **ICEBERG atlas over PubChem.** 91.4M predicted spectra, permitted if the retrieval code is shipped. FORO.md calls it "the biggest new class-2 lead". Unused by us and by the public notebooks. It only covers [M+H]+/[M−H]− at Orbitrap NCE.
- **Other channels:** a CFM-ID 4 / ISDB channel; peak-mass presence against spectra predicted by the public engines.
- **Mass windows:** E16 polarity-specific mass centre (+1.9 ppm positive / +0.5 negative), never scored in MRR; R19 per-view window.
- **17-Nov designs left unfinished:**
  - TC03 (experiments/two_port_pruned_all301_*): protocol and code exist, no results.
  - EC01 energy-change judge, TS01 spectral-pair relation, ISO02 phase B and the E10 cost benchmark: designs only.
- **EnvedaDark composition** (MS2Mol preprint): Arturo was to download it by hand. Status unknown.
- **Heliosli methods visible in public code but never replicated by us:**
  - p1 leader-confidence gate.
  - Methane probe.
  - CV-JOINT: all PubChem isomers of the leader formula + NP table → LightGBM; the leader moves only at margin ≥2.66, 91% precise on their bench.
  - M5 isomer judge.
- **Port pablo's 0.506 deltas onto 0.509:** LOTUS candidates, rank-2 coverage for library hits at cosine 0.72–0.80, cross-mode mass sync, D-L1. Untested as a combination.
- **Negative mode.** The MIST featurizer handles positive mode only, so GEN-INSERT cannot act on negative-only molecules (27 of 400 molecules in the visible test).
- **Adduct handling in the external-library cell** (verified in kernel_v_0509_gen_t07):
  - The neutral mass uses `[M+HCOO]-`, while the test uses `[M+CH2O2-H]-`.
  - `[M+Cl]-` and the water-loss adducts are not handled.
  - Expected effect ≈0.

**Positive locally, never tested on the LB**
- MIST tail only: +0.0076 on R10b; its NP-stratum value was never computed.
- APRIOR+ average: +0.002, not significant.
- GEN-INSERT with fingerprints from the full fine-tune M: twice the timsTOF hits (13.0% vs 6.8%, precision 35% vs 23%), but worse NP fingerprints (0.455 vs 0.534).
  - The checkpoint sits only locally in datasets/casmi26-mist-ft-m; `kaggle datasets list --mine` confirms it was never uploaded.
- GEN-INSERT variants: 64 samples (+8%), "insert or promote".
- FM-TAIL variants run on Kaggle but never submitted: fm0 (pipeline scores only), ice_safe, ice_free.
- TIER-DOC alone, never isolated.
- R94 comparator in the 0.80–0.90 band.
- R21-P1: +0.0086 on R10-384 (3 fixed / 0 damaged). Its confirmation is sealed.
- P15 Morgan + wide-fingerprint pair.
- EPRIOR's two observables that do transfer to NPs: ΔTIC 40→60 eV (r=0.62) and depth at 60 eV (r=0.65).

**Small gains worth stacking.** The list is thin. Only APRIOR+ and the MIST tail have favorable, reasonably clean evidence.
- Both are tail layers, a family whose LB record is −0.013 and −0.003.
- Both are coded on the 0.501 base.
- They should be tested together as one stacked pair on 0.509, not one by one.

**Assets built but unused**
- **Kaggle datasets:** hr-exactmass (1.06 GB), eprior, mist-ft (M050), gen-insert v2 (with the FRIGID environment).
- **Checkpoints:** the ICE-FT checkpoint; the MIST Z/M/M075 checkpoints.
- **Benches:**
  - R10b: lists with all intermediates, evidence parquet, labels with NP status and calibration/confirmation split.
  - P21 documentation bank (23,393 molecules, 1.8M pairs).
  - Fold-safe FPNet panel scores.
  - The COL-SIGNALS 28k bench.
  - 3,036 GEN-INSERT rows.
- **Codex's RunPod reproduction of the public base:** $0.0034 per query for inference, 0 leader differences from Kaggle in the 12-molecule smoke run. It can produce 0.509 lists on new panels.
- **Truncation probes built but never submitted:** kernel_c_0501_top2/top5 would calibrate what rank 2 and ranks 2–5 are worth.
- **PubChem tier arrays:** 105.9M compounds.
- **Sealed reserves, all unopened:** R21/R22 (480 external molecules with cached channels), R32 (1,024), R27 fold 0, V589 (199). Opening any of them needs Arturo's explicit request.

## 4. Contradictions and corrections to the brief

1. **EPRIOR was never measured on R10**, which has no CE; its local evidence was enveda-180. The real R10 sign failures are HR, frozen vs final, DOCLEAD and FM-TAIL, plus the MIST R10 subset: five in total. STATUS line 812 and the FM-TAIL memory repeat the EPRIOR error.
2. **"≈46% / ≈10% / ≈40%" is an inference.**
   - It comes from the K=1 probe on the HR variant (0.490), not on the 0.505 control.
   - Depending on the tail's rank distribution, the absent share ranges from about 32% to 48%.
   - Using R10b's mean tail reciprocal rank (0.281) gives ≈12% of answers at ranks 2–25 and ≈42% absent.
3. **EPRIOR was more than a collision-energy prior.** It bundled CE response, spectrum shape, BPI, adduct ratio and pattern; the submitted run had PATTERN at 0.55.
4. **Two of the negative probes bundled other changes:**
   - DOCLEAD's −0.027 included TIER-DOC (which changes 506/512 tails), with HR in both arms and no NIST filter.
   - MIST's −0.012 included a tail rerank.
   - So "documentation in the tail only" and "MIST tail only" are unmeasured.
5. **The NP stratum predicted the MIST sign only as a point estimate**: −0.005 with a CI crossing zero, against −0.012 on the LB.
6. **The submitted GEN-INSERT fails the brief's own rule.** On real lists its NP stratum is −0.0005 [−0.0015, 0.0000]; its case rests on the simulated-class-3 projection.
   - Also, in R10b the "weak group" has 29% of answers at ranks 2–25. That contradicts the virtual-tier author's claim that answers there are either first or absent.
7. **More than five own layers have been tested on the LB:** E7 −0.002, E9 +0.003, E11 −0.003, and HR with a freer leader −0.053.

**Not verified:**
- What the blank-description submissions were.
- The reproducibility/provenance of the 0.509 base for the final selection (a risk the host has flagged).
- The class split: 16/45/39 per our COMPETITION.md vs 28/20/52 per Bull.
- The GEN-INSERT score.
