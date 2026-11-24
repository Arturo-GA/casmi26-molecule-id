# Inline check (main session, 24-Nov-2026 ~16:40 UTC): families of related molecules inside the organizer's NP examples

Data: data/train.parquet rows with ingest_lib == 'enveda-np-examples' (the organizer's 250 natural-product examples;
1,184 spectra, all timsTOF, 795 positive / 389 negative; adducts [M+H]+ 569, [M-H]- 276, [M+CH2O2-H]- 105, [M+NH4]+ 98,
[M+Na]+ 80, [M-H2O+H]+ 24, [M+K]+ 16). Median 25 heavy atoms. Scripts (read-only, CPU, single thread):
scratchpad/np_family_check.py and scratchpad/np_propagation_ceiling2.py.

Structure (Morgan r2 2048, Tanimoto to the nearest OTHER molecule of the same 250):
- analog at >= 0.5: 111/250; >= 0.6: 87/250 (35 %); >= 0.7: 48; >= 0.8: 29; >= 0.9: 8.
- formula difference to the nearest analog (analogs >= 0.6): +/-O 21, +/-CH2 13, +/-CH2O (methoxy) 7, +/-hexose 5,
  +/-acetyl 4, H2 2, deoxyhexose 1, other 34 (classic natural-product edits).

Spectra (modified cosine of merged spectra per molecule and polarity, 0.01 Da, top-150 peaks, sqrt intensities):
- 67 of the 87 molecules that have a structural analog (>= 0.6) have such an analog among their top-3 spectral neighbours.
- 91 molecules have a spectral neighbour at cosine >= 0.7.

Propagation ceiling (oracle: the neighbour's TRUE structure is known; ONE edit among hydroxylation aromatic/aliphatic,
O-/N-methylation, aromatic methoxylation, O-hexosylation, O-deoxyhexosylation, O-pentosylation, O-acetylation, C=C
hydrogenation, and their reverses; products filtered to the target's monoisotopic mass within 10 ppm):
- the true structure is ONE edit of one of its top-3 spectral neighbours for 30/250 molecules (12.0 %); upper bound over
  any other molecule of the set 43/250 (17.2 %); with a neighbour at cosine >= 0.7: 19 molecules.
- by edit: aliphatic hydroxylation 6, de-hexosylation 5, hexosylation 5, aliphatic dehydroxylation 3, deacetylation 2,
  aromatic dehydroxylation 2, aromatic hydroxylation 2, O-methylation 1, acetylation 1, demethylation 1,
  deoxyhexosylation 1, hydrogenation 1.
- candidate sets are tiny: 57 molecules get a non-empty set (356 candidates in total); the answer is inside for 30 of
  them; set sizes where the answer is inside: 1,1,1,1,1,1,2,2,2,2,3,3,3,3,3,4,4,5,5,5,6,8,8,10,10,11,17,17,21,22.
  (InChIKey first block ignores stereo, so glucose/galactose attachments collapse to one candidate per position.)

Caveats: oracle neighbour identity (on the hidden test the neighbour's structure would be the pipeline's leader, right
~46 % overall and more often for strong library hits); the NP examples are public molecules (most are in MassSpecGym),
so the public pipeline probably already ranks many of them first — the gain would come only where the target's list
lacks the answer; whether the hidden test has the same family structure is unknown (it is NP-heavy, measured by Enveda
on timsTOF, like these examples). Public notebooks process each molecule independently as far as we know, so a
test-set-level (transductive) propagation would be complementary; the 0.509 virtual tier proposes one-step derivatives of
known structures but only for the strong group.

## Second inline check: are the NP examples concentrated in a few taxa? (LOTUS ik14 -> genus table, research/external/np_knowledge_table/lotus_structure_genus.parquet)
- 203/250 examples have LOTUS genus records; kingdoms: plants 176, fungi 68, animals 45 (overlapping).
- They are widespread metabolites: median 8 reported genera per example; top genera Arabidopsis 36, Solanum 36,
  Streptomyces 34, Artemisia 33, Salvia 30, Vicia 30, Prunus 30, Phaseolus 30, Homo 26; top families Fabaceae 93,
  Asteraceae 76, Lamiaceae 58, Solanaceae 54. 169 examples share a genus with >= 10 other examples.
- Interpretation: the examples look like a broad panel of common, well-documented natural products, not the extract of a
  few plants, so a test-set-level TAXONOMIC prior (infer the plant from confident hits, then favour its metabolites) has
  weak support; documentation/popularity priors are already in the public pipeline. Structural families (previous
  section) are a different, stronger signal.

## Third inline check: the same propagation on Codex's R10b panel with the REAL 0.501 lists (scratchpad/r10b_propagation.py, .log, .json)
- Neighbours = other panel molecules whose neutral mass (precursor - adduct) differs by one edit (O, CH2, CH2O, hexose,
  deoxyhexose, pentose, acetyl, H2) and whose merged spectra have modified cosine >= 0.5 (or 0.7); parent = the
  neighbour's LEADER (or its true structure in the oracle variant); best edit product chosen by Tanimoto to X's M050
  fingerprint; insert at rank 2 if not in the list.
- Result: essentially no signal on R10b. Without a gate 133 insertions (61 in the weak group) and 1 hit; MRR -0.0017
  [-0.0029, -0.0004] (NP stratum -0.0045). With the ORACLE parent: 140 insertions, 1 hit. With gates 0.5-0.7 a handful
  of insertions and 0 hits.
- Interpretation: R10b was built to be scaffold-diverse (external molecules, one per identity, many new scaffolds), so it
  has almost no families of one-edit analogs (1,102 molecules have a mass-compatible partner but only by coincidence).
  It cannot validate or refute the idea; the organizer's NP examples (same instrument/lab as the hidden test) do contain
  families (30/250 oracle hits). Whether the hidden test does is the open question; only a leaderboard probe or the GEN
  result can say. Also: picking among positional isomers by the MIST fingerprint is weak (the chosen candidate was the
  answer once).
