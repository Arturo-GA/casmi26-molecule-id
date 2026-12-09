"""Build a private offline notebook and data-only compact bank using verified inputs."""
import ast
import json
import os
from pathlib import Path
import shutil
import sys

from build import HERE, ROOT, digest

SLUG = "casmi26-exp19-complete-parent-profiles"
NOTEBOOK = "casmi26-exp19-compact-bank"
OUT = HERE/"compact"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",",":")),encoding="utf8")


def once(text, old, new):
    if text.count(old)!=1:
        raise ValueError("Unexpected number of matching blocks in the frozen source")
    return text.replace(old,new)


def embedded(cell, name):
    assignment, = [n for n in ast.parse(cell).body if isinstance(n,ast.Assign)
                    and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name]
    return ast.literal_eval(assignment.value), assignment


def notebook(mode):
    folder = HERE/"kernel_head_tail_v2"
    meta = read(folder/"kernel-metadata.json")
    original = folder/meta["code_file"]
    assert digest(original)==read(HERE/"build_receipt_head_tail_v2.json")["notebook_sha256"]
    bank = HERE.parent/"catalogue_cache"/("bank_"+mode)
    cert = read(bank/"bank.json")
    proof = read(bank/"submission_parity.json")
    assert proof["bank"]==digest(bank/"bank.json") and proof["mode"]==mode
    assert cert["complete_original_catalogue"]==(mode=="full")
    target = OUT/mode
    target.mkdir(parents=True,exist_ok=True)
    nb = read(original)
    old = nb["cells"][-1]["source"]
    modules, assign = embedded(old,"_fresh_modules")
    assert assign.lineno==assign.end_lineno==1
    modules["packed_overlay.py"] = (HERE/"packed_overlay.py").read_text(encoding="utf8")
    modules["packed_entry.py"] = (HERE/"packed_entry.py").read_text(encoding="utf8")
    modules["runtime.py"] = once(modules["runtime.py"],"    run(arguments)",
                                 f"    from packed_entry import run_packed\n    run_packed(arguments,globals(),{mode=='full'})")
    for name,source in modules.items():
        compile(source,name,"exec")
    lines = old.splitlines(keepends=True)
    lines[0] = "_fresh_modules = "+repr(modules)+"\n"
    cell = "".join(lines)
    start = cell.index("    if _fresh_sys.version_info[:2] == (3, 13):")
    end = cell.index("    structures = _fresh_one(assets, 'par_smiles.json').parent",start)
    cell = cell[:start]+"    ice_package = _fresh_one(assets, 'bank.json').parent\n"+cell[end:]
    marker = "if IS_RERUN and (not RUN_PIPELINE or not PIPELINE_DONE):"
    cell = once(cell,marker,"_fresh_files_by_hash['bank.json'] = "+repr(digest(bank/"bank.json"))+"\n"+marker)
    compile(cell,"compact_cell.py","exec")
    nb["cells"][-1]["source"]=cell
    nb["cells"][-1]["id"]="exp19-compact-bank"
    meta.update(id="jarturo/"+NOTEBOOK,title=NOTEBOOK,is_private=True,enable_internet=False,code_file=NOTEBOOK+".ipynb")
    meta["dataset_sources"]=[x for x in meta["dataset_sources"] if x!="jarturo/casmi26-iceberg-rdkit-2025-py313"]+["jarturo/"+SLUG]
    code = target/meta["code_file"]
    write(code,nb)
    write(target/"kernel-metadata.json",meta)
    assert read(code)["cells"][:-1]==read(original)["cells"][:-1]
    return modules,code,bank


def test(mode):
    from tempfile import TemporaryDirectory
    import subprocess
    import pandas as pd
    modules,code,bank=notebook(mode)
    output={}
    with TemporaryDirectory(dir=OUT) as d:
        stage=Path(d)
        (stage/"kaggle").mkdir()
        for name,src in modules.items():
            ((stage/"kaggle" if name=="casmi26_retrieval.py" else stage)/name).write_text(src,encoding="utf8")
        # Exercise the new CLI with native ISDB inputs, actual anonymized queries, and complete policy.
        cases={"rypar":("exp03/panel","exp03/base531/results"),"myco":("exp07/myco_panel","exp07/base531/results"),
               "ciead":("exp03/panel/ciead","exp03/base531/ciead/results")}
        for panel,(queries,replay) in cases.items():
            folder=stage/panel
            source=ROOT/queries/"blind/casmi_blind_panel.parquet"
            base=ROOT/replay/"replay_ranked.csv"
            args=[sys.executable,"-B",str(stage/"runtime.py"),"--query",str(source),"--base",str(base),
                    "--ice-structure-data",str(ROOT/"exp01/data/ice"),"--ice-package",str(bank),"--lotus",
                    str(ROOT/"exp01/data"),"--repo",str(stage),"--output",str(folder),"--site","none",
                    "--budget","7200","--tail"]
            env=dict(os.environ,NUMBA_CACHE_DIR=str(OUT/"numba_cache"),OMP_NUM_THREADS="3")
            subprocess.run(args,env=env,check=True)
            expected=HERE/"parity"/(panel+"_head_tail.csv")
            assert (folder/"submission.csv").read_bytes()==expected.read_bytes()
            output[panel]=read(folder/"receipt.json")
            assert output[panel]["queries"]==len(pd.read_csv(base))
            print(panel,"exact panel bytes",flush=True)
    write(OUT/(mode+"_cli_parity.json"),dict(mode=mode,panels=output,notebook=digest(code),bank=digest(bank/"bank.json")))


def package():
    _,code,bank=notebook("full")
    tested=read(OUT/"full_cli_parity.json")
    assert tested["notebook"]==digest(code) and tested["bank"]==digest(bank/"bank.json")
    dest=OUT/"dataset"
    dest.mkdir(exist_ok=True)
    cert=read(bank/"bank.json")
    files={"bank.json":digest(bank/"bank.json"),**cert["sha256"]}
    for name,hashed in files.items():
        if not (dest/name).exists():
            try:
                os.link(bank/name,dest/name)
            except OSError:
                shutil.copyfile(bank/name,dest/name)
        assert digest(dest/name)==hashed
    write(dest/"dataset-metadata.json",dict(id="jarturo/"+SLUG,title="CASMI26 Exp19 complete parent profiles",
      licenses=[dict(name="other")],description="Offline ICEBERG spectra from the public MassSpecGym weights, freshly computed for the full eligible parent catalogue independent of competition queries. Three collision energies, up to 60 merged centi-Dalton peaks. The manifest identifies the public parent metadata and simulator by hash. No measured spectra or test-derived selections are included. Upstream ICEBERG: https://github.com/samgoldman97/ms-pred ."))
    assert {f.name for f in dest.iterdir()}==set(files)|{"dataset-metadata.json"}
    print(dest,len(files),sum((dest/n).stat().st_size for n in files),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dataset":
        package()
    else:
        test(sys.argv[1])
