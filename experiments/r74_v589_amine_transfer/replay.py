"""Replay V589's actual post-retrieval code on the masked, cached R69 control."""
import ast
import contextlib
import hashlib
import importlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
CACHE=PROJECT/"experiments/r69_fresh_mass_confirmation/consumers/output_v1/baseline_observer"
PAYLOAD=PROJECT/"experiments/r69_fresh_mass_confirmation/consumers/upload"
SLICE=HERE/"slice"
WORK=HERE/"run"
INPUT=WORK/"input"
COMP=INPUT/"mass-spectra"
MODULES=PROJECT/"research/r67_class3_generation_audit/source0480/modules"
PUBLIC=PROJECT/"experiments/r48_public_base_transfer/cache/public_bundle"
sys.path[:0]=[str(MODULES),str(PAYLOAD)]
from component_mask import RetrievalMask


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main():
    WORK.mkdir(exist_ok=True);COMP.mkdir(parents=True,exist_ok=True)
    src=next((PROJECT/"research/r74_v589_audit/upstream").glob("*.ipynb"))
    assert sha(src)=="5ca30854be8f92e84a1510996ba71504537b849d3e7e2e77fd7c50ae2c1bf69c"
    cells=["".join(c["source"]) for c in read(src)["cells"]]
    old=["".join(c["source"]) for c in read(PAYLOAD/"public_0480.ipynb")["cells"]]
    assert cells[12]==old[11] and cells[13]==old[12] and cells[14]==old[13]
    extract=read(SLICE/"r74_extract.json")
    assert all(sha(SLICE/f)==h for f,h in extract["files"].items())
    assert extract["public_sha"]==sha(PUBLIC/"final_model.pt")
    for f in ["frozen_candidate_evidence.parquet","outsider_evidence.parquet","submission_baseline0465.csv"]:
        assert sha(CACHE/f)==read(CACHE/"r68_complete.json")["files"][f]
        shutil.copyfile(CACHE/f,WORK/f)
    for f in ["effective_query_spectra.parquet","e004_candidate_inputs.json","neural_public.parquet"]:shutil.copyfile(SLICE/f,WORK/f)
    assert extract["query_sha"]==sha(PAYLOAD/"queries.parquet")
    for name,srcname in [("test.parquet","queries.parquet"),("sample_submission.csv","sample.csv")]:shutil.copyfile(PAYLOAD/srcname,COMP/name)
    guard=RetrievalMask(PAYLOAD)
    hi=INPUT/"hata";bi=INPUT/"massbank";hi.mkdir(exist_ok=True);bi.mkdir(exist_ok=True)
    h=pd.read_parquet(SLICE/"ext_meta.parquet")
    def nist(row):
        return any("nist" in str(v).lower() for v in row)
    deny=np.array([guard.forbidden(str(r.normalized_smiles),str(getattr(r,"inchikey14",""))) or nist(r) for r in h.itertuples(index=False)],dtype=bool)
    h[~deny].reset_index(drop=True).to_parquet(hi/"ext_meta.parquet")
    if "exact_mass" in h:h.loc[~deny,["exact_mass"]].reset_index(drop=True).to_parquet(hi/"ext_mass.parquet")
    for name in ("ext_mz.npy","ext_in.npy"):np.save(hi/name,np.load(SLICE/name)[~deny])
    mb=pd.read_parquet(SLICE/"massbank_spectra.parquet")
    keep=np.array([isinstance(s,str) and not guard.forbidden(s) for s in mb.smiles],dtype=bool)
    mb[keep].to_parquet(bi/"spectra.parquet")
    shutil.copyfile(SLICE/"pool_popularity.csv",INPUT/"pool_popularity.csv")
    if extract["lotus"]:
        lt=pd.read_parquet(SLICE/"candidates_lotus.parquet")
        lt[~lt.smiles.map(guard.forbidden)].to_parquet(INPUT/"candidates_lotus.parquet")
    bundle=WORK/"v80";bundle.mkdir(exist_ok=True)
    for name in ["model.py","features.py","config.json"]:shutil.copyfile(PUBLIC/name,bundle/name)
    for name in ["final_model.pt","config_used.json"]:shutil.copyfile(SLICE/("v80_"+name),bundle/name)
    assert sha(bundle/"final_model.pt")==extract["v80_sha"]
    ns=(MODULES/"neural_scores.py").read_text(encoding="utf8")
    assert ns.count("torch.set_num_threads(4)")==1
    # Both project environments use CPython 3.12; use the existing Torch installation on CPU.
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        rsna=Path.home()/"Documents/Codex/2026-10-04/https-github-com-arturo-ga-https/work/rsna-active/.venv/Lib/site-packages"
        assert (rsna/"torch").is_dir()
        sys.path.append(str(rsna))
    sc={"__name__":"local_scoring"};exec(ns.replace("torch.set_num_threads(4)","torch.set_num_threads(1)"),sc)
    for ev,out in [("frozen_candidate_evidence","neural_ours"),("outsider_evidence","outsider_neural_features")]:
        sc["score"](bundle,"final_model.pt",WORK/(ev+".parquet"),WORK/"effective_query_spectra.parquet",WORK/(out+".parquet"),"cpu")
    code=WORK/"code";code.mkdir(exist_ok=True)
    ids=pd.read_csv(COMP/"sample_submission.csv",dtype=str).molecule_id.tolist()
    env=dict(ROOT=WORK,CODE=code,COMP=COMP,INPUT=INPUT,BASELINE=WORK/"submission_baseline0465.csv",VARIANTS_DIR=WORK/"variants",
             SAMPLE_IDS=ids,PIPELINE_DONE=True,IS_RERUN=True,OUTSIDERS_OK=True,SUBMITTED="CUSTOM",NB_T0=time.time(),
             pd=pd,np=np,os=os,shutil=shutil,hashlib=hashlib,io=io,contextlib=contextlib,importlib=importlib,time=time,Path=Path)
    exec(cells[5],env)
    neural=ast.parse(cells[15])
    blend=next(n for n in ast.walk(neural) if isinstance(n,ast.FunctionDef) and n.name=="_z")
    parent=next(n for n in ast.walk(neural) if isinstance(n,ast.If) and blend in n.body)
    blend_body=[n for n in parent.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=="copyfile")]
    exec(compile(ast.Module(body=blend_body,type_ignores=[]),"<native-v589-ensemble>","exec"),env)
    nf=pd.read_parquet(WORK/"neural_candidate_features.parquet")
    assert nf.neural_ok.all() and np.isfinite(nf.neural_score).all() and nf.molecule_id.nunique()==40
    defs=[n for n in ast.parse(cells[13]).body if isinstance(n,ast.FunctionDef) and n.name in {"build_consensus","identity_map"}]
    exec(compile(ast.Module(body=defs,type_ignores=[]),"<v589-consensus>","exec"),env)
    assert env["build_consensus"]()[0]
    custom=WORK/"variants/submission_CUSTOM.csv"
    shutil.copyfile(custom,WORK/"submission.csv");shutil.copyfile(custom,WORK/"submission_control_V2.csv")
    for i in [14,16,20,21,23]:exec(compile(cells[i],f"<V589-cell-{i}>","exec"),env)
    phys=env["PARALLAX_DIAGNOSTICS"];merge=env["MERGE_REPORT"];mass=env["MASS_REPORT"]
    assert not phys.get("error") and not phys.get("time_budget_exceeded")
    assert not pd.read_csv(WORK/"spectral_parallax_audit.csv").reason.fillna("").str.startswith("error").any()
    assert merge["status"]=="applied" and mass["status"]=="on" and env["MASS_LEAD_REPORT"]["status"]=="ran"
    assert phys["control_sha256"]==merge["input_sha256"]["v2"] and phys["submission_sha256"]==merge["input_sha256"]["physical_v2"]
    apex=cells[24];assert apex.count("hits_count += 1")==1 and apex.count("    _apex_extlib_overlay()")==1
    env["external_hits"]=set()
    apex=apex.replace("hits_count += 1","hits_count += 1\n                external_hits.add(str(mid))")
    exec(apex.replace("    _apex_extlib_overlay()","    _apex_extlib_overlay(str(ROOT),str(INPUT))"),env)
    ext=read(WORK/"apex_extlib_audit.json");assert ext["hits"]==len(env["external_hits"])
    base=pd.read_csv(WORK/"submission.csv",dtype=str,keep_default_na=False)
    assert len(base)==40 and base.smiles.nunique()>1 and base.molecule_id.tolist()==ids
    info=dict(sha256=sha(WORK/"submission.csv"),n=40,external_hits=sorted(env["external_hits"]),external=ext,
        withheld_hata=int(deny.sum()),withheld_massbank=int((~keep).sum()),mass=mass,
        physical_changed=phys.get("changed_rows"),merge=merge["status"],external_ref_rows=[int((~deny).sum()),int(keep.sum())],
        core_source_hash=hashlib.sha256(cells[12].encode()).hexdigest(),v80=extract["v80_sha"],public=extract["public_sha"],
        params=dict(POP_W=env["POP_W"],LIB_HIT_GATE=env["LIB_HIT_GATE"],V8=env["V8"]),lotus_available=extract["lotus"])
    (WORK/"control_lock.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print("V589 control frozen",info["sha256"],flush=True)


if __name__=="__main__":main()
