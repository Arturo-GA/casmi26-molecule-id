# Headroom: where MRR is lost on R10b (final lists of the 0.501 base), by stratum

**Scope and caveats.** R10b is Codex's panel, used read-only: 1,312 external GNPS molecules. 1,298 are Orbitrap-only and 14 include a TOF spectrum. There are no collision energies, and the median molecule has 1 spectrum (the organizer's natural-product examples have 4, all timsTOF). The lists are the **0.501** base's final lists, not 0.509. R10b **over-weights library hits**: 374 molecules have their *exact* query spectrum (the same CCMSLIB accession) in the public extlib. MRR on R10b is 0.691, against about 0.505 on the leaderboard (LB).

Identity is the metric key: pipeline keys from `final_candidate_evidence.parquet`, and RDKit `metric_key` for the 5,451 SMILES that appear only in intermediate lists. "Measured" means computed on R10b or local files. "LB-scaled" is my interpretation. It starts from the truncation probe (top-1 gives 0.456 of 0.490). Dividing the tail value (0.034) by R10b's mean reciprocal rank of tail hits (0.281) gives about 12.1% of molecules at ranks 2–25 on the LB, so about 42% have no answer in the list. Levers that work on the tail are therefore scaled by 12.1/26.1 = 0.46.

## 1. Stage MRR: the full panel is dominated by an extlib artefact (measured)

| stratum | n | pre_apex | after APEX+P5+FR | after NPX | final |
|---|---|---|---|---|---|
| all | 1312 | 0.480 | 0.710 | 0.689 | 0.691 |
| (a) exact query spectrum in extlib | 374 | 0.192 | 0.978 | 0.941 | 0.941 |
| (b) structure in extlib, other spectra | 117 | 0.184 | 0.197 | 0.191 | 0.195 |
| (c) not in extlib | 821 | 0.653 | 0.661 | 0.645 | 0.647 |
| NP stratum (COCONUT pool) | 222 | 0.754 | 0.801 | 0.798 | 0.798 |

- **What R10b is made of (measured):**
  - 797 molecules come from the GNPS **REFRAME** libraries (a drug-repurposing collection, going by the library name).
  - 497 come from the **MULTIPLEX-SYNTHESIS** partitions (synthetic compounds).
  - 18 come from other libraries.
  - (a) is 371/374 MULTIPLEX, (b) is 113/117 MULTIPLEX, and (c) is 97% REFRAME.
  - The "NP" stratum (222) is 162 REFRAME + 54 MULTIPLEX + 6 other molecules that happen to be in COCONUT. Their median NP-likeness is −0.02 (whole panel −0.42; organizer NP examples +1.42). **R10b contains almost no extract-type natural-product chemistry.**
- **Effect of each layer:**
  - APEX + P5 + FR adds **+0.230** (314 rank-1 gained, 4 lost), almost all of it through (a).
  - In (b), 99% of the reference spectra share the query's adduct, yet this stage barely moves them (0.184 → 0.197), and 59% of those answers are absent.
  - NPX costs **−0.022** (35 rank-1 lost, all in molecules without NP annotation). E180X gives +0.002 and APRIOR+UNIQ 0.000.
  - `pre_aprior`, `pre_npx`, `pre_e180x` and `final` hold identical candidate sets; they differ only in order.
- 19 final-absent answers were present before APEX (ranks 3–24, median 19). The APEX/P5/FR stage pushed them out, at a cost of about 0.001.
- **Method consequence:** read rules on (c) (821 molecules; MRR 0.647, CI 0.619–0.675) and on (c)∩NP (165; 0.798, CI 0.748–0.845), never on the whole panel.

## 2. Final lists by stratum (measured; n, MRR, top-1 %, ranks 2–25 %, absent %)

| stratum | n | MRR | top1 | 2–25 | absent |
|---|---|---|---|---|---|
| all | 1312 | 0.691 | 61.7 | 26.1 | 12.2 |
| REFRAME / MULTIPLEX / other | 797/497/18 | 0.654/0.770/0.132 | 55.3/73.8/11.1 | 35.2/11.9/16.7 | 9.5/14.3/72.2 |
| NP pool / no NP annotation | 222/1090 | 0.798/0.669 | 71.2/59.8 | 25.2/26.2 | 3.6/13.9 |
| (c)∩NP / (c)∩no NP | 165/656 | 0.798/0.609 | 69.7/51.1 | 27.9/36.6 | 2.4/12.3 |
| library_max <0.30 | 629 | 0.733 | 66.5 | 23.1 | 10.5 |
| 0.30–0.50 | 425 | 0.716 | 64.5 | 24.5 | 11.1 |
| 0.50–0.70 | 197 | 0.615 | 53.8 | 32.5 | 13.7 |
| 0.70–0.825 | 34 | 0.438 | 29.4 | 52.9 | 17.6 |
| ≥0.825 | 27 | 0.195 | 7.4 | 40.7 | 51.9 |
| weak group (0.509 tier inactive) / tier group | 621/691 | 0.642/0.734 | 56.0/66.9 | 29.0/23.4 | 15.0/9.7 |
| heavy atoms <15 | 157 | 0.641 | 55.4 | 29.9 | 14.6 |
| 15–19 | 572 | 0.691 | 62.6 | 24.5 | 12.9 |
| 20–24 | 249 | 0.695 | 62.2 | 25.7 | 12.0 |
| 25–29 | 105 | 0.661 | 58.1 | 31.4 | 10.5 |
| 30–39 | 109 | 0.761 | 70.6 | 20.2 | 9.2 |
| ≥40 | 120 | 0.710 | 60.0 | 30.0 | 10.0 |
| leader formula = true / wrong | 1189/123 | 0.741/0.203 | 68.1/0 | 21.6/69.1 | 10.3/30.9 |
| positive only / negative only / both | 1011/125/176 | 0.703/0.573/0.704 | 63.7/47.2/60.8 | 23.4/39.2/31.8 | 12.9/13.6/7.4 |
| [M+H]+ only / has [M+Na]+ / has [M+NH4]+ | 774/167/113 | 0.673/0.779/0.814 | 59.9/71.3/78.8 | 26.0/20.4/11.5 | 14.1/8.4/9.7 |
| any TOF spectrum | 14 | 0.170 | 14.3 | 21.4 | 64.3 |
| 1 / 2 / ≥3 spectra | 863/313/136 | 0.673/0.720/0.735 | 59.9/64.2/67.6 | 27.0/26.2/19.9 | 13.1/9.6/12.5 |
| truth PubChem documentation <3 / 3–5 / ≥5 | 379/295/583 | 0.687/0.633/0.720 | 64.9/54.2/62.8 | 15.6/33.6/30.9 | 19.5/12.2/6.3 |
| truth in neither the PubChem tier nor the pool | 55 | 0.709 | 69.1 | 7.3 | 23.6 |
| class: other CHO(S) / terpenoid-like / steroid | 65/9/66 | 0.544/0.313/0.826 | 44.6/22.2/77.3 | 35.4/44.4/18.2 | 20.0/33.3/4.5 |

## 3. Absent answers (160 of 1,312; measured)

- **Catalogue presence:**
  - 139 are in the local PubChem tier only.
  - 8 are in the pool (train + COCONUT).
  - 13 are in neither (4 of the 160 are in the LOTUS genus table).
  - So **91% are retrievable PubChem structures**, and 8% are new relative to the local catalogues.
  - Only 8 of the 160 belong to the NP stratum, so R10b says almost nothing about absent natural products.
- **Extlib status:** (c) 85, (b) 69, (a) 6. The (c) absents are REFRAME drugs, 57% with drug-database depositors.
- **Formula:**
  - The leader has the true formula in 122/160 (76%).
  - The true formula is somewhere in the list in 141 (88%).
  - It is missing from the list in 19.
- **Structural distance:**
  - Maximum Morgan-r2 Tanimoto between the truth and any list member: median 0.34. It is ≥0.5 in 40 cases and ≥0.7 in only 5.
  - Wrong leaders with the same formula as the truth have a median Tanimoto of 0.20 to it.
  - So one-step edits of list members rarely reach these answers. This matches GEN-INSERT, which hit 4 of the 160 true absents (2.5%).
- **Documentation works against them:**
  - Median documentation (ln substances + ln PubMed) is 3.0 for absent truths, against 4.7 for rank-1 truths.
  - The absent truth is above its list's median documentation in 70/146 cases (rank-1 truths: 528/766), and above the list maximum in only 13.
- **Size:** median 18 heavy atoms, the same as the hits.

**Wrong leaders (502):**
- 75% share the truth's formula.
- Median Tanimoto between leader and truth is 0.19.
- Only about 40 are near-isomers (same formula and Tanimoto ≥0.6). The errors are mostly coarse, not fine positional ones.

**Tail answers (342):**
- Rank 2: 95; ranks 3–5: 132; ranks 6–10: 64; ranks 11–25: 51.
- The leader has the truth's formula in 75%.

**Where hits come from:** of the 1,152 present answers, 634 come only from the PubChem channel, 244 from the main pool list and 274 from other or generated sources. Only 18.6% of present truths are pool members.

## 4. Lever ceilings (measured, within-stratum MRR; last column is my interpretation)

| lever | all | (c) | (c)∩NP | weak | neg only | LB-scaled |
|---|---|---|---|---|---|---|
| perfect leader (answers at ranks 2–25 moved to rank 1) | +0.187 | +0.249 | +0.178 | +0.208 | +0.291 | ~+0.087 |
| answers at ranks ≥3 moved to rank 2 (leader kept) | +0.057 | +0.075 | +0.038 | +0.063 | +0.095 | ~+0.026 |
| answers at ranks 3–5 moved to rank 2 | +0.022 | +0.030 | +0.020 | +0.019 | +0.037 | ~+0.010 |
| formula oracle (true-formula candidates first, order kept) | +0.038 | +0.052 | 0.000 | +0.035 | +0.064 | ~+0.018* |
| every absent answer inserted at rank 2 (ceiling) | +0.061 | +0.052 | +0.012 | +0.075 | +0.068 | ~+0.21 |
| shift cost of one rank-2 insertion in every list | −0.019 | −0.026 | −0.030 | −0.022 | −0.025 | ~−0.009 |
| break-even precision per inserted list | 3.9% | 5.2% | 5.9% | 4.4% | 5.1% | ~1.8% |
| break-even hit rate among absent lists | 32% | 51% | >100% | 29% | 37% | ~4.2% |
| absent answers that are in PubChem, if retrieved and ranked like present ones | +0.088 | +0.068 | +0.015 | +0.102 | +0.085 | n/a |

\*Formula oracle, LB-scaled: this covers only the reordering of present answers. It leaves out wrong-formula windows behind absent answers (38 of the 160 R10b absents have a wrong leader formula).

**Composition bias:** R10b has 12% absent and 26% tail; the LB has about 42% and 12%. So R10b under-rates insertion rules about 8-fold (32% vs about 4% break-even hit rate) and over-rates tail and leader rules. A projection that reweights by outcome class would be:

LB Δ ≈ 0.456·Δ(lists with the answer at rank 1) + 0.121·Δ(lists with the answer at ranks 2–25) + 0.423·Δ(lists with no answer)

This is my proposal, an extension of GEN-INSERT's 0.10/0.40 weights.

## 5. The hidden-test chemistry is absent from R10b (measured on local files)

| | organizer NP examples (250, timsTOF) | R10b all | R10b NP pool |
|---|---|---|---|
| flavonoid / terpenoid-like / steroid / coumarin | 14.8 / 9.2 / 9.6 / 4.0% | 0.3 / 0.7 / 5.0 / 0.2% | 0.9 / 1.4 / 9.9 / 0% |
| glycosides (any class) | 13.2% | 0.1% (1 molecule) | 0.5% (that same molecule) |
| N-heterocycle + other N | 39.6% | 74.2% | 65.8% |
| heavy atoms median / p75 / p90 | 25 / 32 / 44 | 19 / 25 / 38 | 19 / 25 / 37 |
| NP-likeness (Ertl, median) | +1.42 | −0.42 | −0.02 |
| spectra per molecule (median) | 4 | 1 | 1 |
| adducts | [M+H]+ 48%, [M−H]− 23%, formate 9%, NH4+ 8% | H+, H−, Na+, NH4+ only | same |

The classes are heuristic SMARTS, checked on 13 reference natural products; they are not NPClassifier.

From the public natural-product benchmark (`research/external/np_panel_benchmark/panel_difficulty.parquet`): the comparison is within the same-formula PubChem window (median 859 isomers). "Fold-safe" is the FPNet model that never saw these molecules.

| pathway (n) | isomers | fold-safe top-1 | fold-safe top-25 | documentation top-1 |
|---|---|---|---|---|
| all (250) | 859 | 7.7% | 73% | 71% |
| shikimate/phenylpropanoid (63) | 413 | 8.1% | 92% | 63% |
| alkaloids (59) | 3,896 | 5.3% | 53% | 70% |
| terpenoids (41) | 317 | 2.4% | 71% | 66% |
| flavonoids, superclass (32) | 340 | 6.2% | 94% | 50% |

Where documentation does not rank the truth first (71 molecules), the fold-safe model puts it first in 4 and in its top 5 in 22.

## 6. Largest headroom pockets, ranked by LB-scaled size

1. **Absent answers: about 42% of molecules on the LB.**
   - Ceiling for rank-2 insertion: about +0.21. The shift cost is about 0.009 per inserted list, so an insertion breaks even at about 1.8% precision per inserted list (about a 4.2% hit rate among absent lists).
   - On R10b these answers are poorly documented PubChem isomers carrying the leader's formula, structurally far from every list member.
   - *New signal:* a **retrieval** insertion at rank 2 only. Take the best non-listed candidate from the whole same-formula PubChem/LOTUS/COCONUT window, ranked by an independent spectrum model (our MIST M050 fingerprint, or the fold-safe FPNet). Do not use documentation for this ranking.
   - This complements GEN-INSERT: generation reaches 2.5% of true absents, while retrieval can in principle reach 91% of the R10b absents (76% with the leader's formula).
   - Confidence: medium on the size (the LB composition is inferred). Reachability is unknown: it must be measured (the hit rate among absents on R10b (c) and on timsTOF class-3 simulations). The tier SMILES and fingerprints are not on this PC.
2. **Answers at ranks 2–25: about 12% of molecules on the LB, worth 0.034.**
   - Moving them to rank 1 is worth about +0.087. Moving ranks ≥3 to rank 2 is worth about +0.026, and ranks 3–5 alone about +0.010.
   - 75% are confusions between same-formula isomers that differ in coarse structure.
   - *Implication:* most of the value sits at rank 1, which is ruled out because five own layers lost on the leaderboard. A re-ranker that touches only the tail is capped near +0.01.
   - Confidence: high on R10b, medium on the LB figure.
3. **Formula and adduct errors.**
   - On R10b, 9.4% of leaders have the wrong formula (MRR 0.203 in those lists), 16% in negative-only lists, and 0% in the NP stratum. The formula oracle is worth +0.038 on R10b, about +0.018 on the LB, plus part of pocket 1.
   - The hidden test has formate adducts and about 4–5 spectra per molecule; R10b has neither.
   - *New signal:* a multi-spectrum adduct/formula consensus (cheap, CPU). Use it for the tail order and to choose which formula window the retrieval in pocket 1 queries. Validate on timsTOF panels, not on R10b.
   - Confidence: low to medium.
4. **Negative-only lists: 9.5% of R10b molecules but 13% of its lost MRR.**
   - MRR 0.573 (CI 0.50–0.64) against 0.703 for positive-only lists; 39% of answers in the tail; formula oracle +0.064 within the stratum.
   - In the NP examples, [M−H]− is 23% of spectra and formate 9%.
   - This overlaps the 0.509 tier's "non-positive" trigger.
   - Confidence: low to medium.
5. **Isomer discrimination inside natural-product classes (flavonoids, glycosides, terpenoids): cannot be measured on R10b.**
   - For flavonoids, documentation picks the right answer only 50% of the time, while the spectral model keeps it in its top 25 94% of the time (top-1 only 6%).
   - *New signal:* a sugar-position/aglycone check that compares the Y0 aglycone ion with the candidate's aglycone formula, plus retro-Diels–Alder fragments, used as a rank-2 promoter. A plain hexose-loss bonus did not help, according to the NP knowledge table's README.
   - Only the LB or the NP examples can measure this, and the public models saw the NP examples, so they are optimistic.
   - Confidence: low on the size.
6. **High library-match lists (library_max ≥0.825): 27 lists, MRR 0.195, 52% absent, 0.017 of lost panel MRR.**
   - R10b is disjoint from train, so a high match is always an analog. The absent truths are distant from it (median Tanimoto about 0.4; 3 of 14 are ≥0.7).
   - The 0.509 virtual tier already covers these lists, and the pocket is small. Confidence: medium.
7. **R10b artefacts (a pocket of method, with no LB value).**
   - 37% of the panel is MULTIPLEX, and APEX alone adds +0.23. The NP stratum is made of drugs that happen to be in COCONUT, and NPX is penalized there (−0.022).
   - The NP stratum's correct sign for MIST-VOTE was probably luck, since that stratum contains no NP chemistry (my interpretation).
   - Confidence: high.

## 7. What I could not verify

- **The ~42% absent share on the LB** is inferred from one truncation probe on the 0.490 variant.
  - I cannot tell whether those hidden-test answers are in PubChem or COCONUT. In the NP examples, 249/250 are in COCONUT and 246/250 are in the PubChem window. If the hidden test resembled them, its absent answers would be ranking failures rather than novel structures.
  - A one-submission "pool-only" probe would measure the share of LB MRR that comes from outside the pool: drop the non-pool candidates and keep the order.
- I have no PubChem-window ranks for the absent truths.
- I did not check how the base engine handles formate adducts.
- The 14 TOF molecules are too few to say anything about the instrument.
- LOTUS presence comes only from the local genus table.

Files are in the scratch folder `C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom/`:
- Scripts: `prep.py`, `scan_tier.py`, `analyze.py`–`analyze4.py`, `levers_final.py`, `npex.py`.
- Tables: `mols_enriched.parquet` (one row per molecule) and `cands.parquet`.
- Logs: `analyze.log`, `analyze2.log`.

No project file was modified.
