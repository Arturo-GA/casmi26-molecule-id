"""Exercise both exclusion scopes and compile the pinned inference adaptations."""
import ast
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from adapter import frozen_cell, outer_cell, patch_runner
from prepare import CACHE, EXP, HERE, ROOT, save_json, sha


def register(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    legacy = EXP/"r69_fresh_mass_confirmation/consumers/upload"
    sys.path.insert(0, str(legacy))
    sys.path.insert(0, str(ROOT/"tools"))
    register("legacy_component", legacy/"component_mask.py")
    masks = register("component_mask", HERE/"masking.py")
    payload = CACHE/"local_check"
    payload.mkdir(exist_ok=True)
    # A local read-only link to the same lookup used by the private runner.
    for name, src in [("mask.json", CACHE/"mask.json"), ("reference_identity_lookup.parquet", legacy/"reference_identity_lookup.parquet")]:
        dst = payload/name
        if not dst.exists():
            os.link(src, dst)
        assert sha(dst) == sha(src)
    os.environ.update(R68_PAYLOAD=str(payload), R80_LOOKUP_SHA=sha(legacy/"reference_identity_lookup.parquet"))
    full, training = masks.mask("spectra"), masks.mask("train_only")
    lookup = pq.read_table(legacy/"reference_identity_lookup.parquet").to_pandas()
    truth = pd.read_csv(CACHE/"evaluation_only.csv")
    aliases = lookup[lookup.group_token.isin(full.groups)]
    assert all(full.forbidden(s,k) for s,k in zip(aliases.normalized_smiles, aliases.metric_key))
    train_only = truth.loc[~(truth.coconut|truth.annotated_cid)]
    assert set(training.groups) <= set(full.groups)
    for row in truth.itertuples():
        s = aliases.loc[aliases.metric_key.eq(row.key), "normalized_smiles"].iloc[0]
        assert training.forbidden(s, row.key) == (not (row.coconut or row.annotated_cid))
    nr = lookup.loc[~lookup.group_token.isin(full.groups) & lookup.metric_key.notna()].iloc[:1000]
    assert not any(full.forbidden(s) for s in nr.normalized_smiles)
    from pubchem_mask import patch_pubchem_sources
    oldnb = json.loads((legacy/"public_0480.ipynb").read_bytes())
    frozen = ROOT/"research/r67_class3_generation_audit/source0480"
    newnb = json.loads(next((ROOT/"research/r74_v589_audit/upstream").glob("*.ipynb")).read_bytes())
    assert oldnb["cells"][11]["source"] == newnb["cells"][12]["source"]
    compiled = []
    for i in (3,28,32,34,48,50):
        code = (frozen/"frozen"/f"cell_{i:02d}.py").read_text(encoding="utf-8")
        changed = frozen_cell(i, code)
        compile(changed, f"cell_{i}", "exec")
        if i == 34:
            literals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(code).body
                        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                        and n.targets[0].id in ("CORE", "V17_PATCH", "RUNNER")}
            _, _, runner, _ = patch_pubchem_sources(literals["CORE"], literals["V17_PATCH"], literals["RUNNER"])
            assert "pool_reference_indices(pmass" in runner and "V17_PATCH = _r80_public_stores" in changed
        compiled.append(i)
    orig_runner = (frozen/"modules/runner.py").read_text(encoding="utf-8")
    compile(patch_runner(orig_runner), "r80_runner", "exec")
    for i in (6,15,24):
        src = "".join(newnb["cells"][i]["source"])
        compile(outer_cell(i, src), f"outer_{i}", "exec")
    queries = pq.read_table(CACHE/"queries.parquet").to_pandas()
    assert {"molecular_formula","smiles","normalized_smiles","inchikey14","ingest_lib"}.isdisjoint(queries.columns)
    assert set(queries.molecule_id) == set(truth["query"])
    assert queries.spectrum_id.nunique() == len(queries)
    report = dict(status="LOCAL_CONTRACTS_PASSED", queries=len(truth), scans=len(queries),
                  spectral_alias_rows=len(aliases), spectral_groups=len(full.groups),
                  independent_kept=len(truth)-len(train_only), training_only_excluded=len(train_only),
                  other_identity_controls=len(nr), frozen_cell_checks=compiled,
                  remote_model_execution=False, private_kernel_sha=sha(CACHE/"kernel/kernel.py"))
    save_json(HERE/"checks.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
