"""Route V589 to the research queries, retaining its ranking and native budgets."""
import hashlib
import json
import os
from pathlib import Path


def once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Unexpected number of anchors for {old[:90]}")
    return code.replace(old, new)


def frozen_cell(i, code):
    if i == 3:
        return once(code, "set_matplotlib_formats('svg', 'png')", "pass")
    if i == 28:
        return once(code, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}",
                    "assert comp == os.path.realpath(os.environ['R61_COMP'])")
    if i == 32:
        from engine2_mask import patch_engine_cell
        code = patch_engine_cell(code)
        return once(code, "from engine2_mask import install_engine2_mask",
                    "from component_mask import install_engine2_mask")
    if i == 34:
        from pubchem_mask import patch_pubchem_cell
        code = patch_pubchem_cell(code)
        # Apply the R68 window to the train-derived pool. Keep the independent
        # PubChem stores open, including close structures absent from local annotations.
        hook = "CORE, V17_PATCH, RUNNER, _r68_pc_receipt = _r68_patch_pc_sources(CORE, V17_PATCH, RUNNER)"
        code = once(code, hook, "_r80_public_stores = V17_PATCH\n" + hook +
                    "\nV17_PATCH = _r80_public_stores\n_r68_pc_receipt['before_pubchem_pass1'] = False"
                    "\n_r68_pc_receipt['covers_stores'] = []")
        return code
    if i == 48:
        from engine2_mask import patch_validation_cell48
        from pubchem_mask import patch_backfill_cell
        return patch_validation_cell48(patch_backfill_cell(code))
    if i == 50:
        # This cell exports diagnostic lists; Engine2 omits a query with an
        # empty mass window. The audit verifies that the engine processed it.
        anchor = "assert processed <= set(map(str, eng))"
        return once(code, anchor, "from engine2_mask import audit_engine2_coverage\n"
                    "    audit_engine2_coverage(scope)\n"
                    "    eng = {mid: eng.get(mid, dict(smiles=[], keys=[])) for mid in processed}")
    return code


def patch_runner(code):
    target = "        exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)"
    dispatch = """        if i in (6, 9, 12, 14, 16, 18, 20):
            continue  # descriptive plots and the labelled benchmark are unused in inference
        from r80_adapter import frozen_cell
        cell = frozen_cell(i, ''.join(c['source']))
        exec(compile(cell, f'pipeline_cell_{i}', 'exec'), scope)
        if i == 26:
            scope['COMP'] = os.environ['R61_COMP']
        if i == 36:
            from component_mask import mask_reference_caches
            mask_reference_caches(scope)
        if i == 37:
            from component_mask import mask_main_candidates
            mask_main_candidates(scope)
"""
    return once(code, target, dispatch.rstrip())


def outer_cell(i, code):
    if i == 6:
        marker = "assert COMP is not None, 'Attach the competition data (enveda-CASMI26-molecule-id-mass-spectra)'"
        return once(code, marker, marker + "\nCOMP=Path(os.environ['R61_COMP'])")
    if i == 15:
        code = once(code, "_hits.append(_p)", "if 'casmi26-scorer-train-v80' in _p.parts: _hits.append(_p)")
        call = "    OUTSIDERS_OK = score_outside_candidates(needed=True)"
        return once(code, call, "    R80_OUTSIDER_CALL_HOURS = (time.time() - NB_T0) / 3600\n" + call)
    if i == 24:
        return once(code, "    _apex_extlib_overlay()", "    _apex_extlib_overlay(str(ROOT), str(R80_EXT))")
    return code


def install_runner(scope):
    runner = patch_runner(scope["MODULES"]["runner.py"])
    compile(runner, "r80_runner", "exec")
    scope["MODULES"]["runner.py"] = runner
    scope["MODULE_SHA256"]["runner.py"] = hashlib.sha256(runner.encode()).hexdigest()


def validate_core(root, scope, ids):
    import numpy as np
    import pandas as pd
    for flag in ("RUN_PIPELINE", "IS_RERUN", "PIPELINE_DONE", "NEURAL_OK", "CONSENSUS_OK"):
        assert scope.get(flag), flag
    # Native V589 deliberately skips this optional stage after its own time guard.
    # Any earlier failure still needs independent diagnosis.
    if not scope["OUTSIDERS_OK"]:
        assert scope["R80_OUTSIDER_CALL_HOURS"] >= scope["TIME_GUARD_HOURS"], "unexplained outsider skip"
    for src in ("r80_main_spectral.json", "r68_engine2_mask.json"):
        report = json.loads((root / src).read_bytes())
        if src.startswith("r80"):
            assert report["reference_caches"]["identities_removed"] == 500
            assert report["main_library"]["remaining_forbidden"] == report["external_library"]["remaining_forbidden"] == 0
        else:
            assert report["status"] == "PASS_ENGINE2_RETRIEVAL_MASK"
            assert report["library"]["withdrawn_groups_found"] == 500
            assert {x["query_id"] for x in report["record_checks"]} == ids
    core = json.loads((root / "v43_execution_receipt.json").read_bytes())
    assert core["input_molecules"] == core["processed_molecules"] == core["output_rows"] == len(ids)
    assert core["placeholder_rows"] == core["main_errors"] == 0
    assert core["pubchem_lists"] == len(ids)
    for model in ("ice", "gl"):
        stage = core["stages"][model]
        assert stage["status"] == "ok" and stage.get("n_mols_scored", 0) > 0, stage
        assert not stage.get("n_pred_fail") and not stage.get("n_feat_fail"), stage
    for src in ("neural_public", "neural_ours", "neural_candidate_features"):
        rows = pd.read_parquet(root/(src + ".parquet"))
        assert set(rows.molecule_id) == ids and rows.neural_ok.all() and np.isfinite(rows.neural_score).all()
    return core
