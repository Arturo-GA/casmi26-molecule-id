R68 evaluator: prepared, not executed on real predictions.

Files owned by curator:
  curator_protocol.txt             Predeclared scientific gate and limits.
  curator_adapter_review.txt       Mask, exposure, and full-pipeline requirements.
  curator_evaluate.py              Fail-closed audit and only then private label join.
  curator_contract_checks.py       Explicit synthetic identities only.

After BOTH isolated notebooks finish and root explicitly supplies the two
r68_complete.json SHA256 hashes, the curator may run:

.venv\Scripts\python.exe -I experiments\r68_full_mass_repair\curator_evaluate.py --baseline-dir <control_output> --mass-dir <mass_output> --baseline-freeze <control_complete_sha256> --mass-freeze <mass_complete_sha256> --launch-manifest <approved_revision_upload/launch_manifest.json> --launch-manifest-sha256 <approved_launch_sha256> --out experiments\r68_full_mass_repair\evaluation_v1 --ack-after-root-freeze-notice

The flags baseline-freeze and mass-freeze take SHA256 strings, not file paths.
Refuses overwrite. All committed outputs and every runtime channel are checked
before LABEL_JOIN_GATE is written and before the private answers file is opened.
The answer source is ONLY the same R67B panel. No other reserves or R66 access.

Technical revisions: no v1 BUILD or v1 manifest is hardcoded. Both completed
arms must bind to the same explicitly supplied approved launch manifest and
adapter-source hashes. Original scientific source, generation patch, panel,
mask, weights, prior and gate remain fixed. r68_executed_sources.json and
r68_executed_frozen_cells.json are required committed artifacts. The curator
compares all recorded original cells against the pinned frozen notebook and
permits source modifications only in the predeclared plumbing/mask cells.
Engine2 must audit all20 valid-mass queries; absence from ENG is permitted only
for the exact set with zero audited candidates, never for a missing/error row.

Engine2 resume revision: the evaluator now requires explicit REUSED_SEALED_V2,
the fixed shared cache/freeze, inherited mask receipt, both original source-run
commitments, and the newly executed loader's separate hash. It verifies all8
archived provenance files against the frozen origin and every replayed candidate
against the current mask. Original Engine2 keys and ordering are retained even
where they differ from metric normalization. Both arms must share exactly this
cache; no Engine2 refit/inference is claimed for the new runs. A control-only
completion never authorizes opening labels: both frozen full arms remain needed.

Public output: RESULTS.json and LABEL_JOIN_GATE.json (aggregate only).
Private output: per_query_private.json; root must not inspect it while blinded.

The statistical gate uses exact fractions: mean RR25 over20 must improve and
not one of8 intact controls may lose RR25. No rounded threshold, significance
claim, independent-confirmation claim, or submission authorization. The old
R67B new generated target is tracked as a preidentified diagnostic, not an
additional gate. Source and actual model fingerprints remain fixed.

Compile passed. Synthetic checks passed: malformed final ordering, generated
flag, stage rank, duplicate identity, lineage, and forbidden retrieved candidate
are rejected; unchanged result fails; positive gain passes; positive overall
gain with individual control damage fails. The first fixture creation attempt
hit Windows TemporaryDirectory mode0700 ACL restrictions before prediction
checks; the test now retains small ordinary-directory synthetic fixtures.
No scientific gate was relaxed. No real R68 labels or predictions were opened.
