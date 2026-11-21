"""Resume the last native V589 cell from the published, blinded R80 v1 artifacts."""
import ast
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zlib

import pandas as pd
import pyarrow.parquet as pq
from rdkit import rdBase

from adapter import once, outer_cell, validate_core
from check_contracts import register
from prepare import CACHE, EXP, HERE, ROOT, sha

REC = CACHE/"recovery_v1"
ORIGINAL = REC/"original"
MOUNTS = REC/"mounts"
FINAL = CACHE/"remote_v1"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    part = path.with_name(path.name + ".partial")
    part.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    os.replace(part,path)


def packet():
    source = CACHE/"kernel/kernel.py"
    build = read(HERE/"build.json")
    assert sha(source)==build["kernel_sha"]==read(HERE/"launch.json")["kernel_sha256"]
    bindings = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(source.read_bytes()).body
                if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in {"PACK","DIGEST"}}
    raw = zlib.decompress(base64.b64decode(bindings["PACK"]))
    assert hashlib.sha256(raw).hexdigest()==bindings["DIGEST"]==build["packet_sha"]
    return json.loads(raw),build


def verify_core(bundle,build):
    rows = read(REC/"session_log.json")
    def event(text):
        hits = [r["time"] for r in rows if text in r["data"]]
        assert len(hits)==1, text
        return hits[0]
    assert event("R80 cell 23 done") < event("AssertionError: OUTSIDERS_OK")
    # Both timestamps bracket the call conservatively. NB_T0 was set before the first
    # marker, and the optional function runs after the second marker in native cell 15.
    elapsed = (event("ENSEMBLE neural = ")-event("R80 cell 6 done"))/3600
    constants = ast.parse(bundle["outer"]["5"]).body
    threshold, = [ast.literal_eval(n.value) for n in constants if isinstance(n,ast.Assign) and
                  isinstance(n.targets[0],ast.Name) and n.targets[0].id=="TIME_GUARD_HOURS"]
    assert "if elapsed_h >= TIME_GUARD_HOURS:" in bundle["outer"]["13"]
    assert bundle["outer"]["15"].index("ENSEMBLE neural = ") < bundle["outer"]["15"].index("score_outside_candidates(needed=True)")
    assert elapsed >= threshold and not any("Neural scorer" in r["data"] and "outside candidates" in r["data"] for r in rows)
    files={v["path"] for v in read(REC/"outputs.json")}
    assert {"submission.csv","v43_execution_receipt.json","r80_main_spectral.json"}<=files and "outsider_neural_features.parquet" not in files
    assert rdBase.rdkitVersion=="2026.03.3"
    queries = ORIGINAL/"r80_queries/test.parquet"
    obs = pq.read_table(queries).to_pylist()
    assert hashlib.sha256(json.dumps(obs,sort_keys=True,separators=(",",":")).encode()).hexdigest()==build["observed"]
    assert len(obs)==build["spectra"] and len({r["spectrum_id"] for r in obs})==len(obs)
    ids={r["molecule_id"] for r in obs}
    caps=dict(RUN_PIPELINE=True,IS_RERUN=True,PIPELINE_DONE=True,NEURAL_OK=True,CONSENSUS_OK=True,
              OUTSIDERS_OK=False,R80_OUTSIDER_CALL_HOURS=elapsed,TIME_GUARD_HOURS=threshold)
    core=validate_core(ORIGINAL,caps,ids)
    assert set(core["processed_ids"])==ids and core["scoring_rerun"]
    assert sha(ORIGINAL/"v43_mounted_input_hashes.json")==core["mounted_input_inventory"]["sha256"]
    assert sha(queries)==core["test"]["sha256"] and sha(ORIGINAL/"r80_code/mask.json")==build["mask_sha"]
    assert sha(ORIGINAL/"ours_bundle/final_model.pt")==build["scorer_sha"]["casmi26-scorer-train-v80"]
    assert "NEURAL input failures kept at baseline: 0" in "".join(r["data"] for r in rows)
    assert event("V1 rebuilt exactly:") < event("R80 cell 15 done") and event("Exact V2 control:") < event("R80 cell 15 done")
    assert all(read(ORIGINAL/p)["mask_sha256"]==build["mask_sha"] for p in ("r68_engine2_mask.json","r80_main_spectral.json"))
    physical=read(ORIGINAL/"spectral_parallax_report.json")
    assert not physical.get("error") and not physical["time_budget_exceeded"] and physical["rows"]==len(ids)
    assert not pd.read_csv(ORIGINAL/"spectral_parallax_audit.csv").reason.fillna("").str.startswith("error").any()
    merged=read(ORIGINAL/"merge_report.json")
    v8=read(ORIGINAL/"v8_report.json")
    assert merged["status"]=="applied" and v8["mass"]["status"]=="on" and v8["mass_lead"]["status"]=="ran"
    csv=ORIGINAL/"submission.csv"
    previous=ORIGINAL/"submission_before_mass_lead.csv"
    assert sha(previous)==merged["output_sha256"]
    table=pd.read_csv(csv,dtype=str,keep_default_na=False).set_index("molecule_id").smiles
    pre=pd.read_csv(previous,dtype=str,keep_default_na=False).set_index("molecule_id").smiles
    assert table.index.is_unique and set(table.index)==ids and pre.index.equals(table.index)
    assert sum(table!=pre)==v8["mass_lead"]["leader_moves"]==sum(table.str.split(";").str[0]!=pre.str.split(";").str[0])
    audit=dict(native_guard_hours=threshold,elapsed_lower_bound_hours=elapsed,processed=len(ids),
               baseline_before_external=sha(csv),published_files=len(files),log=sha(REC/"session_log.json"),
               remote_status="ERROR",remote_error="AssertionError: OUTSIDERS_OK",core_seconds=core["elapsed_seconds"])
    return ids,audit


def external_mask(bundle, build):
    legacy=EXP/"r69_fresh_mass_confirmation/consumers/upload"
    path=CACHE/"local_check"
    assert sha(path/"mask.json")==build["mask_sha"] and sha(path/"reference_identity_lookup.parquet")==bundle["pins"]["reference_identity_lookup.parquet"]
    assert sha(legacy/"component_mask.py")==bundle["pins"]["component_mask.py"]
    sys.path.insert(0,str(legacy))
    sys.path.insert(0,str(ROOT/"tools"))
    register("legacy_component",legacy/"component_mask.py")
    # Execute the mask exactly as shipped in the original research kernel.
    ns={}
    exec(compile(bundle["code"]["component_mask.py"],"frozen_r80_mask","exec"),ns)
    os.environ["R80_LOOKUP_SHA"]=bundle["pins"]["reference_identity_lookup.parquet"]
    return ns["RetrievalMask"](path, "spectra")


def complete():
    bundle,build=packet()
    ids,audit=verify_core(bundle,build)
    if (FINAL/"r80_lock.json").exists():
        lock=read(FINAL/"r80_lock.json")
        assert lock["prediction_sha"]==sha(FINAL/"r80_blind_rankings.csv") and lock["source"]==build["source_sha"]
        print("Recuperación ya sellada",lock["prediction_sha"],flush=True)
        return
    mask=external_mask(bundle,build)
    assert len(mask.groups)==500
    ext_source=bundle["code"]["r80_external.py"]
    # Windows hardlinks preserve the query file bytes across these local directories.
    ext_source=once(ext_source,".symlink_to(comp/'test.parquet')",".hardlink_to(comp/'test.parquet')")
    ns={}
    exec(compile(ext_source,"frozen_external_slice","exec"),ns)
    snapshot=read(REC/"reference_versions.json")
    for slug,spec in snapshot.items():
        for name, expected in spec["sha256"].items():
            assert sha(MOUNTS/slug.split("/")[-1]/name)==expected
    FINAL.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REC) as scratch:
        root=Path(scratch)
        ext=root/"external"
        shutil.copyfile(ORIGINAL/"submission.csv",root/"submission.csv")
        os.link(ORIGINAL/"frozen_candidate_evidence.parquet",root/"frozen_candidate_evidence.parquet")
        print("Aplicando las exclusiones espectrales a ambas bibliotecas",flush=True)
        receipt=ns["ext_slice"](MOUNTS,ext,ORIGINAL/"r80_queries",mask)
        assert receipt["hata"]>0 and receipt["massbank"]>0
        print("Referencias admisibles",receipt,flush=True)
        cell=outer_cell(24,bundle["outer"]["24"])
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(cell,"V589_native_cell24","exec"),dict(ROOT=root,R80_EXT=ext))
        log=buf.getvalue()
        assert "SUCCESS:" in log and "Total references after Source B:" in log and "loading error:" not in log
        (REC/"native_cell24.log").write_text(log,encoding="utf-8")
        ext_stats=read(root/"apex_extlib_audit.json")
        assert ext_stats["molecules"]==len(ids)
        final=pd.read_csv(root/"submission.csv",dtype=str,keep_default_na=False).set_index("molecule_id").smiles
        before=pd.read_csv(ORIGINAL/"submission.csv",dtype=str,keep_default_na=False).set_index("molecule_id").smiles
        assert final.index.equals(before.index) and set(final.index)==ids and len(final)==len(ids)
        changed=(final!=before)
        assert int(changed.sum())==ext_stats["promoted"]
        from evaluate import identity
        invalid=duplicate=0
        for q,seq in final.items():
            keys=[identity(s.strip()) for s in seq.split(";") if s.strip()]
            assert 1<=len(keys)<=25
            invalid+=keys.count(None)
            valid=[k for k in keys if k is not None]
            duplicate+=len(valid)-len(set(valid))
            if changed[q]:
                smiles=seq.split(";")[0]
                assert not mask.forbidden(smiles)
        assert invalid==0
        dest=FINAL/"r80_blind_rankings.csv"
        shutil.copyfile(root/"submission.csv",dest)
        for name in ("r80_main_spectral.json","v43_execution_receipt.json"):
            shutil.copyfile(ORIGINAL/name,FINAL/name)
        write(FINAL/"r80_external_slice.json",receipt)
        audit.update(native_cell24=hashlib.sha256(bundle["outer"]["24"].encode()).hexdigest(),sources=snapshot,
                     slice=receipt,external=ext_stats,changed_queries=final.index[changed].tolist(),output=sha(dest),
                     validation_code=sha(HERE/"adapter.py"),recovery_code=sha(HERE/"recover_v1.py"))
        write(HERE/"recovery_v1.json",audit)
        lock=dict(status="BASELINE_LOCKED",queries=len(ids),spectra=build["spectra"],observed=build["observed"],
                  protocol=build["protocol"],source=build["source_sha"],mask_sha=build["mask_sha"],
                  prediction_sha=sha(dest),invalid_slots=invalid,duplicate_slots=duplicate,extlib=ext_stats,
                  core_seconds=audit["core_seconds"],recovery=sha(HERE/"recovery_v1.json"))
        write(FINAL/"r80_lock.json",lock)
        print("500 listas selladas",ext_stats,"duplicados",duplicate,flush=True)


if __name__=="__main__":
    complete()
