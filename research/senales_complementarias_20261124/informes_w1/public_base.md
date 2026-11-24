# public_base: how the best public pipeline (ishankarnick 0.509) is built, and its blind spots

**Sources.** The 0.509 notebook (50 cells). Its cell 15 embeds 8 helper modules and the pinned `frozen_0465.ipynb` (59 cells); I decoded both into scratch. Also: the other notebooks in `public_bases_20261124`, `heliosli_cells/`, our smoke run `kaggle_out/v_gen_t07_0509_v2/`, Codex's R10b log (read only, for timings), and a census I ran on `train.parquet`. **Cn** = cell n of the 0.509 notebook; **Fn** = cell n of frozen_0465. My interpretations are marked *(interp.)*.

## 1. Pipeline

| Stage | Cells | What it does |
|---|---|---|
| Engine 2 | F32 | **Candidates:** COCONUT, ChEBI/LIPID MAPS, PubChemLite and train structures, ±10 ppm (30 ppm fallback). **Evidence:** library and precursor-shifted library match, analogs, prvsiyan FP models, MetFrag-lite. **Ranking:** two HGB rankers fitted at runtime on shipped simulation rows, blended 0.88/0.12. Top 40. |
| PubChem channel | F34 | **Tier:** 105.9 M rows plus 47k supplement rows, ±10 ppm. **Shortlist:** ECFP4 pass 1 keeps 5,000, plus the 200 best-documented. **Score:** FPNet A+B + 0.5·fold-safe fold0. S = z(f·z) + 0.15·(pop + 0.5 spectral depositor + 1.0 NP + 0.5 ln(1+LOTUS refs) + 0.5 ln(1+synonyms)). Pool keys excluded. Top 25. |
| Engine 1 (Özer v4n) | F36–39 | **Pool:** 710,701 structures (train-only 248,440, COCONUT-only 436,515, both 25,746), ±10 ppm of the median neutral mass. **Generated:** up to 150 derivatives of up to 6 train analogs. **Channels:** library, analog, FPNet full1 (trained on all folds, including the 250 NP examples), MetFrag-lite, subformula. **Ranking:** 4 LightGBM boosters. Top 60, re-ordered by z + 0.15·pop. |
| Forward models | F41 | ICEBERG 2.1 and GLACIER, both MassSpecGym checkpoints, score same-formula groups. **ICEBERG:** positive [M+H]+ and [M+Na]+ only, 5,400 s. **GLACIER:** [M+H]+ only, 4,000 s; molecules with no [M+H]+ get NH4 or water-loss proxies. **Use:** rerank z + 1·z(GL). ICEBERG only re-orders the PubChem list and acts as the fallback in F52 (`BASE_ICE` and `CELL19_ICE` are off). |
| PubChem merge | F43 | Only when lib_max < 0.9. PubChem-only structures get **5 fixed slots** (2–10 or 4–20). The channel's top structure goes to rank 1 if (S > 6 and pop ≥ 5) or margin > 150. |
| Fusion | F45–53 | RRF 1/(3+r_E1) + 0.6/(3+r_E2), top 40, then GLACIER. One vote per InChIKey14. DreaMS and overflow fill empty slots. MetFrag-lite for lists with no forward-model score. The Engine 2 leader goes to rank 2 (F53). |
| Neural consensus | C18 | Saner v1 + popwenman v80, 0.5·z each (public kit architecture, trained on competition train). They score the final 25 plus up to 20 outsiders. Rank 1 weight 0.25; ranks 2–25 weight 0.75. |
| Fragment check, Variant M | C19, C24 | **Rank-1 swap:** untrained MetFrag-lite on the V2 order, only if library match < 0.87 and ≥ 3 spectra. The old leader is pinned at rank 2. **DocPrior:** 0.12 each on ranks 2–25. Then K14 dedup and outsider fill. The LOTUS fill does nothing in 0.509: its dataset is not attached. |
| Mass | C23, C26 | **Prior:** centre −1.5 ppm, free within ±3 ppm, full penalty at 8 ppm, ranks 2–25. **Rank-1 rule:** if the leader is more than 5 ppm off and lib < 0.9, a rank-2 or rank-3 candidate within 3 ppm takes rank 1. |
| N-1c D-L1 | C28 | Network over [M+H]+ and [M−H]− spectra only. Modified cosine ≥ 0.6 with ≥ 6 peaks, train anchors, λ = 0.35, leader locked. |
| ExtLib overlay | C29 | 198,464 GNPS-full spectra (117 NIST-derived rows dropped) plus MassBank, 322,624 references in total. Same polarity, precursor within ±10 ppm. Cosine ≥ 0.80 with ≥ 4 peaks: rank 1. Cosine 0.72–0.80: rank 2. |
| P5 tail, FR 3-25 | C37, C39 | **P5:** reruns Engine 1 with "transformable first" parents; new derivatives at ranks 3–25. **FR 3-25:** FRNet, ranks 1–2 locked. |
| Priors | C41–47 | **APRIOR:** enveda-180 adduct pattern, ranks 2–25. **UNIQ:** a structure that leads several molecules drops to rank 2 in the weaker ones. **NPX:** p(NP), ranks 2–25 plus a guarded rank-1 swap. **E180X:** moves enveda-180 non-NP structures to the end, at any rank. |
| **Virtual NP tier (the 0.509 addition)** | C49 | 47.7 M one-step derivatives of the pool. Window −3 to +4.6 ppm, about 2,800 rows. Score: z(f·z) + 0.25·learned prior. The top 40 are re-ordered by the bgunshui v2 and x1full scorers. A structure is inserted if s > z of the displaced candidate + 1.0 (1.5 for rank 1), at most 10 per list, plus 8 more at ranks 3–10. **Strong group only.** |

**The two groups** (C49 lines 99–118):
- **Weak:** every spectrum positive, library_max < 0.825, and ExtLib left rank 1 unchanged.
- **Strong:** everything else.
- The author reports that the weak group holds 0.127 of 0.500, that reversing its lists drops it to 0.006, and that the tier's own top 25 scores 0.000 in it.

**Rules that write rank 2:** F53, C24, C26, C28, C29 tier 2, C43, C46, C49, and our GEN-INSERT. C18 re-sorts ranks 2–25 after F53.

## 2. What each stage uses and leaves out

**`enveda-np-examples` census** (my script; the closest proxy for the hidden test: 250 molecules, 1,184 timsTOF spectra):
- 33% of spectra are negative-mode. 59% of molecules have at least one negative spectrum; 7% have only negative spectra.
- 16% of molecules have no [M+H]+; 8% have neither [M+H]+ nor a proxy.
- 42% have fewer than 3 spectra, so the rank-1 fragment rule never applies to them.
- 35% of spectra carry 2–5 collision energies.
- 30% of molecules have more than 30 heavy atoms (13% more than 40). 11% contain a hexose ring.

**Gaps by topic:**
- **Forward models:** no negative-mode coverage at all, mean CE only.
- **Kit scorers:** `features.py` (sha a97ad9b3) has no token for `[M+CH2O2-H]-`, `[M-H2O+H]+`, `[M-2H2O+H]+` or `[M-H2O-H]-`. These get token 0, which covers 11.7% of NP spectra (train uses the same names, so this loses information rather than causing a mismatch). There is no instrument input, and m/z is encoded coarsely.
- **Engine 2:** its merged view pools both polarities, with CE fixed at 25.
- **N-1c:** [M+H]+ and [M−H]− only.
- **ExtLib** (my census of `ext_meta.parquet`): 99.4% positive, 98% Orbitrap, 98% from GNPS MULTIPLEX-SYNTHESIS-LIBRARY. **141,899 of its 147,414 structures (96%) are outside the pool**, and they are never scored as candidates.
- **PubChem:** at most 5 PubChem-only structures per list. Channel ranks 6–25 only reach the outsider pool, which only fills empty slots.
- **Combining spectra:** the kit scorers average all spectra with no quality weighting. ExtLib and UNIQ use the best single spectrum.
- **Formula:** never assigned explicitly. It enters only through the windows, Engine 1's subformula and element features, same-formula grouping, and the mass prior.
- **Generation:** only from train analogs (Engine 1, P5) or one-step derivatives (VT, strong group). Nothing two-step, no glycoside assembly, no de novo.
- `base_peak_intensity` is unused anywhere, and no stage refers to a second GPU (grep: 0 hits), so **the second T4 sits idle**.

## 3. Runtime and headroom

| Stage | 12 molecules, T4 (our smoke run) | 400 molecules, L40S (Codex R10b, 0.501 base) |
|---|---|---|
| Frozen pipeline | 19.7 min (Engine 2 636 s, PubChem 99 s, Engine 1 169 s, simulators 169 s) | 48.2 min (Engine 2 456 s, PubChem 659 s, Engine 1 208 s, simulators 930 s) |
| N-1c / P5 / FR | 442 / 151 (failed) / 9 s | 278 / 338 / 48 s |
| APRIOR / UNIQ / NPX / E180X | 109 / 63 / 83 / 2 s | 68 / 14 / 61 / 4 s |
| VT | 85 s (about 6.5 s per molecule) | not run (no VT in that base) |
| GEN-INSERT (ours) | 364 s for 11 rows | not run |
| **Total** | **43 min** | **68 min** |

- P5's smoke failure (`'Engine 1 rerun molecules differ'`) comes from comparing the 12 processed molecules with 400 rows, so it is most likely a smoke-only artifact.
- Hidden reruns take about 5 h 20 min for these bases (our notes) and about 6 h for the 0.509 (its author).
- Time guards:
  - outsiders: 7.5 h
  - FR: skipped past 8.2 h
  - P5: 5,400 s, and not started past 8.6 h
  - VT: min(6,000 s, 8.75 h − 900 s − elapsed)
  - ICEBERG / GLACIER budgets: 5,400 / 4,000 s
- *(interp.)* That leaves about 3 h of headroom on the first GPU, plus a free T4 for about 6 h.

## 4. How the top public notebooks differ

- **0.509 versus kozykappa 0.505:** the code differs only by 3 lines that pin the v80 scorer, 3 lines that drop the NIST-derived rows (kozykappa keeps them), and the VT cell. The author's paired board scores with the tier: 0.505→0.509, 0.500→0.501, 0.495→0.497, 0.492→0.500.
- **0.505 versus 0.500:** NPX and E180X.
- **pablodiegoo 0.506** (byte-identical to easonyanyan v62): the same stack with alexchilton v80, an omni-adduct N-1c, dual-mode mass sync (3 ppm), LOTUS backfill, and ExtLib with a 15 ppm gate. Cross-adduct ExtLib matching is coded but switched off.
- **ozertuu "0.510":** pablo's notebook plus one line in E180X. It actually scores 0.505.
- **heliosli 0.508** (private weights; it starts from the 0.477 line):
  - an isomer reranker that leaves train structures in place;
  - **p1**, a per-list confidence model. On the board, its lowest 30% of lists have a correct rank 1 22% of the time, against 56% for the rest.
  - **CV-JOINT:** every PubChem isomer of the leader's formula is scored by fold-safe FPNet, the channel score, an NP retrieval model and NP membership, then ranked by LightGBM. The winner swaps into rank 1 at margin ≥ 2.66 or goes to rank 2 at ≥ 0.58;
  - FRIGID on GPU 1 in the background, inserting at rank 2 when similarity ≥ 0.7 and the structure has ≤ 30 heavy atoms.

## 5. Blind spots, ranked

**1. The weak group's missing answers.** No candidate source works there: VT is excluded and scores 0.000 there; generation only uses train analogs; PubChem-only structures are capped at 5.
- *(interp.)* From the author's 0.127→0.006, assuming full 25-entry lists and 125 public molecules:
  - there are at most 15 rank-1 hits;
  - ranks 2–25 hold about 0.006–0.015 MRR, concentrated at ranks 2–3;
  - so a rank-2 insertion breaks even at roughly 1.5–3% precision, and **ranks 6–25 are almost free space**.
- Signals:
  - GEN-INSERT (pending, ref 58833337);
  - a retrieval twin with an encoder other than FPNet, scoring the PubChem and COCONUT isomers of the leader's formula (correct in 76–80% of R10b lists with no answer), with a gated rank-2 insert;
  - more generated or retrieved candidates at ranks 6–15;
  - a free first probe: the outsiders already scored in `outsider_neural_features.parquet` (up to 20 per molecule: PubChem ranks 6–25, fusion overflow, Engine 2, Engine 1 tail). Today they are used only by `OUTSIDER_FILL` in C24; they could go to weak-group ranks 6–25.
- Plug-in points:
  - after C49, rebuilding the stratum from `frozen_candidate_evidence.parquet`, `submission_pre_apex_extlib.csv`, `submission_pre_uniq.csv` and `submission_before_vt.csv`;
  - `vt_core._tier` already reads `<prefix>mass.npy` stores, including the PubChem tier;
  - for GPU 1, a launcher cell between C16 and C18 that waits for `execution_receipt.json` (heliosli cell 11 pattern).

**2. No confidence estimate per list.** All gates are fixed thresholds.
- A p1 model can be built from `frozen_candidate_evidence.parquet` (main, prefusion, engine2 and pubchem ranks, ice, gl, library_max) and `neural_candidate_features.parquet`. heliosli's recipe is public (`GP1_CFG` in `heliosli_cells/cell_25.py`); its rr3 and rra views are private, so the model would be refitted on R10b's NP stratum.
- Use: decide where to insert at rank 2 in the strong group, and measure the gate with a methane probe.
- Plug-in: a cell after C19 that only writes values.

**3. Large NPs and glycosides.** 30% of NP examples have more than 30 heavy atoms; VT only adds or removes one sugar; in our bench FRIGID's hit rate is about 3% at 30–40 heavy atoms and below 1% above that.
- Signal: glycoside assembly from aglycone plus sugars, guided by neutral losses (162.053, 146.058, 132.042, 176.032).
- Plug-in: the GEN cell. Effort is high.

**4. ExtLib structures as candidates.** Add the 141,899 non-pool structures as a `VT_CFG['EXTRA']` tier. vt_core already supports extra tiers, so C49 needs no new code.
- *(interp.)* Most are synthetic MSL conjugates, so their relevance to the hidden test is unproven.

**5. Negative mode.** 59% of NP molecules have a negative spectrum; forward models, N-1c (apart from [M−H]−) and ExtLib (1,156 negative spectra out of 198,581) see nothing in those spectra. Formate (9% of NP spectra) has no kit token, and MassBank in C29 only matches [M±H] precursors.
- Signals: diagnostic ions (HSO4− 96.960, glucuronate 175.025, quinate 191.056, gallate 169.014), or a retrained scorer added as a third `VT_CFG['NEURAL']` entry.
- Expected effect is small.

**6. Too many rules write rank 2.** Eight public rules plus ours, with nothing arbitrating between them. An arbitration learned on R10b NP is low risk (rank 1 never moves) and has a low ceiling.

**Do not repeat:**
- **Ours:** BPI (−0.175), isotope peaks (0), the HR model on ranks 2–25 (−0.011 to −0.015), EPRIOR (−0.013), DOCLEAD (−0.027), FM-TAIL (−0.003), MIST-VOTE (−0.012).
- **Public:** APRIOR-G (0.459), NX (0.414), RR8 (0.460), DreaMS re-rank (0.472), and tier, taxonomy or network ordering in the weak group (0.000).

**Not verified:** runtimes on the hidden test, the size of the hidden weak group, whether P5 passes in the hidden rerun, ICEBERG/GLACIER budgets, MSL chemistry in the hidden test, and heliosli's per-layer gains.
