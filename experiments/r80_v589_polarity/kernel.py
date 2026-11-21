"""Execute the blinded V589 baseline. Built with PACK and DIGEST by build.py."""
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import zlib
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate(root, slug, name):
    paths = [p for p in root.rglob(name) if slug in p.parts]
    if not paths:
        raise FileNotFoundError(f"{slug}/{name}")
    return min(paths, key=lambda p: (len(p.parts), str(p)))


def prepare_inputs(bundle, comp, mounts):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd
    data = locate(mounts, "enveda-CASMI26-molecule-id-mass-spectra", "train.parquet")
    assert sha(data) == bundle["train"]
    comp.mkdir()
    (comp/"train.parquet").symlink_to(data)
    schema = pq.read_schema(data.parent/"test.parquet").remove_metadata()
    cols = [c for c in schema.names if c not in ("molecule_id", "spectrum_id")]
    wanted = {row: (mid, j) for mid, rows in bundle["indices"].items() for j, row in enumerate(rows)}
    assert len(wanted) == bundle["spectra"]
    source = pq.ParquetFile(data)
    offset, queries = 0, []
    all_rows = sorted(wanted)
    from bisect import bisect_left
    for i in range(source.num_row_groups):
        n = source.metadata.row_group(i).num_rows
        indices = all_rows[bisect_left(all_rows, offset):bisect_left(all_rows, offset+n)]
        if indices:
            part = source.read_row_group(i, columns=cols, use_threads=False)
            values = part.take(pa.array([r-offset for r in indices])).to_pylist()
            for idx, row in zip(indices, values):
                mid, j = wanted[idx]
                queries.append(dict(molecule_id=mid, spectrum_id=f"{mid}_{j:04d}", **row))
        offset += n
    queries.sort(key=lambda r: (r["molecule_id"], r["spectrum_id"]))
    assert len(queries) == len(wanted)
    encoded = json.dumps(queries, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == bundle["observed"]
    pq.write_table(pa.Table.from_pylist(queries, schema=schema), comp/"test.parquet", compression="zstd")
    ids = sorted(bundle["indices"])
    pd.DataFrame(dict(molecule_id=ids, smiles=["C"]*len(ids))).to_csv(comp/"sample_submission.csv", index=False)
    return set(ids)


def run(bundle):
    import pandas as pd
    base, mounts = Path("/kaggle/working"), Path("/kaggle/input")
    os.chdir(base)
    comp, payload, ext = base/"r80_queries", base/"r80_code", base/"r80_ext"
    payload.mkdir()
    template = locate(mounts, "casmi26-r69-paired-consumer-inputs", "reference_identity_lookup.parquet").parent
    for name, expected in bundle["pins"].items():
        original = template/name
        assert sha(original) == expected, name
        local = "legacy_component.py" if name == "component_mask.py" else name
        (payload/local).symlink_to(original)
    for name, content in bundle["code"].items():
        (payload/name).write_text(content, encoding="utf-8")
    (payload/"mask.json").write_bytes(base64.b64decode(bundle["mask"]))
    assert sha(payload/"mask.json") == bundle["mask_sha"]
    ids = prepare_inputs(bundle, comp, mounts)
    os.environ.update(R61_COMP=str(comp), R68_PAYLOAD=str(payload), R80_LOOKUP_SHA=bundle["pins"]["reference_identity_lookup.parquet"],
                      R61_AUDIT_DIR=str(base), CASMI_SAMPLE_PATH=str(comp/"sample_submission.csv"),
                      CASMI_TEST_PATH=str(comp/"test.parquet"), PYTHONPATH=str(payload)+os.pathsep+os.environ.get("PYTHONPATH",""),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", MPLBACKEND="Agg")
    sys.path.insert(0, str(payload))
    from bootstrap import verify_weights
    from r80_adapter import install_runner, outer_cell, validate_core
    from r80_external import ext_slice
    verify_weights(payload)
    for slug, expected in bundle["scorers"].items():
        assert sha(locate(mounts, slug, "final_model.pt")) == expected
    prior = locate(mounts, "casmi26-pubchem-popularity-prior", "pool_popularity.csv")
    assert sha(prior) == bundle["prior"]
    cells = {int(i): src for i, src in bundle["outer"].items()}
    cells[12] = "".join(json.loads((template/"public_0480.ipynb").read_bytes())["cells"][11]["source"])
    assert hashlib.sha256(cells[12].encode()).hexdigest() == bundle["cell12"]
    scope = dict(__name__="r80_v589", R80_EXT=ext)
    for i in sorted(cells):
        print("R80 cell", i, "start", flush=True)
        code = outer_cell(i, cells[i])
        if i == 24:
            core = validate_core(base, scope, ids)
            assert scope["MERGE_REPORT"]["status"] == "applied" and scope["MASS_REPORT"]["status"] == "on"
            assert scope["MASS_LEAD_REPORT"]["status"] == "ran"
            assert not scope["PARALLAX_DIAGNOSTICS"].get("error")
            assert not scope["PARALLAX_DIAGNOSTICS"].get("time_budget_exceeded")
            errors = pd.read_csv(base/"spectral_parallax_audit.csv").reason.fillna("").str.startswith("error")
            assert not errors.any()
            assert sha(base/"ours_bundle/final_model.pt") == bundle["scorers"]["casmi26-scorer-train-v80"]
            ext_receipt = ext_slice(mounts, ext, comp, __import__("component_mask").mask("spectra"))
            (base/"r80_external_slice.json").write_text(json.dumps(ext_receipt))
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                exec(compile(code, "V589_cell24", "exec"), scope)
            print(log.getvalue(), flush=True)
            assert "loading error:" not in log.getvalue() and "SUCCESS:" in log.getvalue()
            assert "Total references after Source B:" in log.getvalue()
        else:
            exec(compile(code, f"V589_cell{i}", "exec"), scope)
        if i == 6:
            assert scope["RUN_PIPELINE"] and scope["IS_RERUN"] and scope["COMP"] == comp
            scope["display"] = scope["tiles"] = scope["note"] = lambda *a, **k: None
        if i == 12:
            install_runner(scope)
        print("R80 cell", i, "done", flush=True)
    from metric_key import metric_key
    final = pd.read_csv(base/"submission.csv", dtype=str, keep_default_na=False)
    assert set(final.molecule_id) == ids and len(final) == len(ids)
    invalid, duplicate = 0, 0
    for values in final.smiles:
        keys = [metric_key(s.strip()) for s in values.split(";") if s.strip()]
        assert 1 <= len(keys) <= 25
        invalid += keys.count(None)
        valid = [k for k in keys if k is not None]
        duplicate += len(valid) - len(set(valid))
    ext_stats = json.loads((base/"apex_extlib_audit.json").read_bytes())
    assert ext_stats["molecules"] == len(ids)
    shutil.copyfile(base/"submission.csv", base/"r80_blind_rankings.csv")
    report = dict(status="BASELINE_LOCKED", queries=len(ids), spectra=bundle["spectra"], observed=bundle["observed"],
                  protocol=bundle["protocol"], source=bundle["v589"], mask_sha=bundle["mask_sha"],
                  prediction_sha=sha(base/"r80_blind_rankings.csv"), invalid_slots=invalid,
                  duplicate_slots=duplicate, extlib=ext_stats, core_seconds=core["elapsed_seconds"])
    (base/"r80_lock.json").write_text(json.dumps(report, indent=2))
    print("R80 locked", report, flush=True)


if __name__ == "__main__":
    packed = zlib.decompress(base64.b64decode(PACK))
    assert hashlib.sha256(packed).hexdigest() == DIGEST
    run(json.loads(packed))
