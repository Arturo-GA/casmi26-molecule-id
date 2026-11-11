R70 v2 candidate — prepared, not deployed or launched

Scope: correct only the historical-parent comparison and improve diagnosis.
Original source/search, analogue order, mass grammar, selection policy, masks,
CPU limits, all40 queries and target masses are unchanged. No new accuracy claim.

Files for a separate reviewed v2 payload:
- census_runner.py: f9208125094f75e4d70a12d5bb0bb61bad31c43f34717fe298e8ad50eacec934
- parent_parity.py: 3e6b117a47255a8807507289b7d492f855bc931c571650e8ff96808d3be73d76
  This is an additional flat manifest dependency. Do not change the v1 upload.

New artifacts / fields:
- r70_parent_attempts.jsonl is flushed before historical parity checking, one
  attempted query with all100 retrieved SID/similarity/shift/mass values. Thus a
  future mismatch can be diagnosed without reconstructing missing observations.
- Successful per-query records retain the prior fields, plus
  historical_positional_parity, historical_tie_equivalence,
  historical_parity_mode and both prefixes in historical_parent_diagnostic.
- r70_census.json and r70_complete.json separate positional_exact_queries from
  tie_equivalent_queries and state the changed audit contract explicitly.
- complete.files includes the attempts file; wrapper's existing hash validation
  accepts and validates this additional artifact. No completeness weakening.
- NumPy version is now reported, alongside Python/RDKit already recorded.

Permitted exception:
Only6 fully visited parents, identical6 selected SIDs, no historical cap150,
identical score at EVERY rank, exact perSID score/shift/target-relative mass,
delta/tolerance/combination count/SMILES. A permutation within an exact-score
group qualifies as tie equivalence; the list is never resorted to historical
order. No approximate float comparisons. Non-tie movement, cutoff membership
change, changed values or incomplete-prefix permutation remains fatal.

Validation:
9 regression groups PASS in TEST_RESULTS.json. The exact v1 failure is reproduced
on a synthetic internal tie permutation; v2 admits it with an explicit different
parity mode. Negative fixtures reject non-ties, changed membership, cap150,
short prefixes and changed attributes. All18 real partial query records/106
parents remain POSITIONAL_EXACT under the candidate comparator.

The actual query19 failure is NOT yet proved to be a tie permutation: v1 did not
save its failed neighbor list. A future reviewed run must demonstrate that
condition, or stop with the expanded diagnostic. No automatic relaunch is part
of this candidate. Partial R70 evidence is not a uniform40-query panel and must
not be supplied as though complete to R71.
