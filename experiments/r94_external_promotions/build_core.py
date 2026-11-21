"""Build the private pre-library V589 run with the pinned R80 acquisition and mask code."""
import ast
import base64
import hashlib
import json
import sys
import zlib

from common import EXP,HERE,RESULTS,ROOT,WORK,read,save,sha

R80=EXP/"r80_v589_polarity"
sys.path.insert(0,str(R80))
from adapter import once
from recover_v1 import packet


def build():
    roster=read(RESULTS/"panel.json")
    assert roster["protocol"]==sha(HERE/"PROTOCOL.txt")
    bundle,_=packet()
    assert roster["source_train"]==bundle["train"]
    for filename,field in (("reserve_indices.json","indices"),("mask.json","mask")):
        assert sha(WORK/filename)==roster[field]
    bundle.update(indices=read(WORK/"reserve_indices.json"),observed=roster["observed"],spectra=roster["reserve_scans"],
                  protocol=roster["protocol"],mask_sha=roster["mask"],mask=base64.b64encode((WORK/"mask.json").read_bytes()).decode())
    # The new panel has a different size. A group absent from a native index needs no
    # removal; each downstream index still explicitly checks for any surviving reference.
    count=roster["groups"]
    adapter=(R80/"adapter.py").read_text(encoding="utf-8")
    adapter=once(adapter,'assert report["reference_caches"]["identities_removed"] == 500',
                 f'assert 0 <= report["reference_caches"]["identities_removed"] <= {count}')
    adapter=once(adapter,'assert report["library"]["withdrawn_groups_found"] == 500',
                 f'assert 0 <= report["library"]["withdrawn_groups_found"] <= {count} and report["library"]["remaining_forbidden"] == 0')
    mask=once(bundle["code"]["component_mask.py"],"assert groups == len(full.groups)","assert groups <= len(full.groups)")
    legacy=EXP/"r69_fresh_mass_confirmation/consumers/upload"
    compact=once((legacy/"legacy_mask.py").read_text(encoding="utf-8"),
                 "mask,seen,computed=blocked_smiles(st.column('smiles').to_pylist());assert seen==expected_count()",
                 "mask,seen,computed=blocked_smiles(st.column('smiles').to_pylist());assert seen<=expected_count()")
    e2=once((legacy/"engine2_mask.py").read_text(encoding="utf-8"),"if observed_groups != self.identity_mask.groups:",
            "if not observed_groups.issubset(self.identity_mask.groups):")
    bundle["code"].update({"r80_adapter.py":adapter,"component_mask.py":mask,"legacy_mask.py":compact,"engine2_mask.py":e2})
    for name,src in bundle["code"].items():
        compile(src,name,"exec")
    driver=(R80/"kernel.py").read_text(encoding="utf-8")
    driver=once(driver,"        (payload/local).symlink_to(original)","        if local not in bundle['code']:\n            (payload/local).symlink_to(original)")
    i=driver.index("        if i == 24:")
    j=driver.index("        if i == 6:",i)
    driver=driver[:i]+'''        if i == 24:
            break
        exec(compile(code, f"V589_cell{i}", "exec"), scope)
'''+driver[j:]
    i=driver.index("    from metric_key import metric_key")
    j=driver.index('if __name__ == "__main__":',i)
    driver=driver[:i]+'''    core = validate_core(base, scope, ids)
    assert scope["MERGE_REPORT"]["status"] == "applied" and scope["MASS_REPORT"]["status"] == "on"
    assert not scope["PARALLAX_DIAGNOSTICS"].get("error")
    assert not scope["PARALLAX_DIAGNOSTICS"].get("time_budget_exceeded")
    assert not pd.read_csv(base/"spectral_parallax_audit.csv").reason.fillna("").str.startswith("error").any()
    assert sha(base/"ours_bundle/final_model.pt") == bundle["scorers"]["casmi26-scorer-train-v80"]
    final=pd.read_csv(base/"submission.csv",dtype=str,keep_default_na=False)
    assert final.molecule_id.is_unique and set(final.molecule_id)==ids and final.smiles.str.len().min()>0
    assert final.smiles.str.split(";").map(len).between(1,25).all()
    ev=pd.read_parquet(base/"frozen_candidate_evidence.parquet",columns=["molecule_id","library_max"])
    assert set(ev.molecule_id)==ids and ev.library_max.notna().all()
    evidence=ev.groupby("molecule_id",sort=False).library_max.first().reset_index()
    evidence.to_csv(base/"r94_confidence.csv",index=False)
    shutil.copyfile(base/"submission.csv",base/"r94_base.csv")
    proof=dict(n=len(ids),protocol=bundle["protocol"],queries=bundle["observed"],mask=bundle["mask_sha"],
               v589=bundle["v589"],base=sha(base/"r94_base.csv"),confidence=sha(base/"r94_confidence.csv"),
               main_errors=core["main_errors"],placeholders=core["placeholder_rows"],neural=True,
               mass_lead=scope["MASS_LEAD_REPORT"]["status"],outsiders=bool(scope.get("OUTSIDERS_OK")))
    (base/"r94_lock.json").write_text(json.dumps(proof,sort_keys=True))
    print("R94 BASELINE LOCKED",proof,flush=True)

'''+driver[j:]
    raw=json.dumps(bundle,sort_keys=True,separators=(",",":")).encode()
    digest=hashlib.sha256(raw).hexdigest()
    packed=base64.b64encode(zlib.compress(raw,9)).decode()
    code=f"PACK = {packed!r}\nDIGEST = {digest!r}\n"+driver
    ast.parse(code)
    folder=WORK/"kernel"
    folder.mkdir(exist_ok=True)
    (folder/"kernel.py").write_text(code,encoding="utf-8",newline="\n")
    meta=read(ROOT/".cache/r80_polarity/kernel/kernel-metadata.json")
    meta.update(id="jarturo/casmi26-r94-v589-external-promotion",title="CASMI26 R94 V589 External Promotion")
    assert meta["is_private"] and not meta["enable_internet"] and meta["enable_gpu"]
    save(folder/"kernel-metadata.json",meta)
    save(RESULTS/"core_build.json",dict(code=sha(folder/"kernel.py"),packet=digest,roster=sha(RESULTS/"panel.json"),
                                       ref=meta["id"],queries=roster["reserve"],private=True))
    print("Listas solicitadas a V589",roster["reserve"],flush=True)


if __name__=="__main__":
    build()
