"""CPU-only validation of the exact Engine2 computation source, not a cache loader."""
from __future__ import annotations
import ast
import base64
import hashlib
import json
import platform
from pathlib import Path

SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA='d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
CELLS=(2,5,26,28,30,32)
AUDIT_PATH='/kaggle/working/r68_engine2_mask.json'

def digest(data):return hashlib.sha256(data).hexdigest()

def extract(payload):
    source=Path(payload)/'public_0480.ipynb'
    assert digest(source.read_bytes())==SOURCE_SHA,'Unpinned outer source'
    outer=json.loads(source.read_text(encoding='utf-8'));values={}
    for node in ast.parse(''.join(outer['cells'][11]['source'])).body:
        if not isinstance(node,ast.Assign) or len(node.targets)!=1:continue
        target=node.targets[0]
        if isinstance(target,ast.Name) and target.id in ('MODULES','MODULE_SHA256','FROZEN_B64','FROZEN_SHA256'):
            values[target.id]=ast.literal_eval(node.value)
        elif isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='MODULES':
            values['MODULES'][ast.literal_eval(target.slice)]=ast.literal_eval(node.value)
    assert set(values)=={'MODULES','MODULE_SHA256','FROZEN_B64','FROZEN_SHA256'}
    assert set(values['MODULES'])==set(values['MODULE_SHA256'])
    for name,text in values['MODULES'].items():assert digest(text.encode())==values['MODULE_SHA256'][name],name
    raw=base64.b64decode(values['FROZEN_B64'],validate=True)
    assert digest(raw)==values['FROZEN_SHA256']==FROZEN_SHA
    return json.loads(raw)

def prepare_cells(frozen):
    from engine2_mask import patch_engine_cell
    result={}
    for number in CELLS:
        original=''.join(frozen['cells'][number]['source']);code=original
        if number==28:
            old="assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
            assert code.count(old)==1
            code=code.replace(old,"assert comp == os.path.realpath(os.environ['R69_COMP'])")
        elif number==32:
            code=patch_engine_cell(original)
            # Replace only a validation that cannot distinguish legitimate emptiness
            # from failure. The original computation and exports stay unchanged.
            old="assert ENG, 'R68 Engine2 channel failed or returned no lists'"
            assert code.count(old)==1
            code=code.replace(old,"assert 'rr' in globals() and rr.returncode==0, 'Engine2 subprocess failed'")
            code+=("\nfrom engine2_mask import audit_engine2_coverage as _r69_coverage\n"
                   "_R69_ENGINE2_COVERAGE=_r69_coverage({'te':_te,'ENG':ENG},"+repr(AUDIT_PATH)+")\n"
                   "assert _R69_ENGINE2_COVERAGE['queries']==40\n")
        compile(code,f'pipeline_cell_{number}','exec')
        result[number]=dict(original=original,code=code,cell=number,
            original_sha256=digest(original.encode()),executed_sha256=digest(code.encode()))
    return result

def emitted_sources(code):
    """Evaluate only literal setup/emit expressions; never import or run models."""
    tree=ast.parse(code)
    initial=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ENG_FILES' for t in n.targets))
    files=ast.literal_eval(initial.value)
    # The proven mask patch adds two literal strings and one .replace operation.
    strings={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('_r68_old','_r68_new'):
            strings[n.targets[0].id]=ast.literal_eval(n.value)
    assert set(strings)=={'_r68_old','_r68_new'}
    assert files['casmi_engine.py'].count(strings['_r68_old'])==1
    files['casmi_engine.py']=files['casmi_engine.py'].replace(strings['_r68_old'],strings['_r68_new'])
    writes=[n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
            and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write']
    assert len(writes)==1
    files['eng_runner.py']=ast.literal_eval(writes[0].value.args[0])
    assert set(files)=={'pv.py','pv_fp.py','casmi_engine.py','eng_runner.py'}
    for name,text in files.items():compile(text,name,'exec')
    assert 'workers=1, w_pv=0.88' in files['eng_runner.py']
    return files

def check(payload,receipt_path=None):
    frozen=extract(payload);cells=prepare_cells(frozen)
    emitted=emitted_sources(cells[32]['code'])
    report=dict(status='PASS_NEW_ENGINE2_SOURCE_PREFLIGHT',python=platform.python_version(),
        source_sha256=SOURCE_SHA,frozen_sha256=FROZEN_SHA,execution_mode='NEW_SINGLE_ORIGIN_COMPUTATION',
        cells=[{k:r[k] for k in ('cell','original_sha256','executed_sha256')} for r in cells.values()],
        emitted_source_sha256={name:digest(text.encode()) for name,text in emitted.items()},
        selected_cells=list(CELLS),stops_after_cell=32,cached_predictions_loaded=False,
        query_spectra_loaded=False,answer_ledger_loaded=False,weights_loaded=False,gpu_used=False,
        numerical_inference_validated=False,old_engine2_cache_used=False)
    if receipt_path:Path(receipt_path).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report

def neutral_mass_helper(payload):
    """Only pinned public constants/function, no library, numba, models or training."""
    import numpy as np
    cells=prepare_cells(extract(payload));text=emitted_sources(cells[32]['code'])['pv.py']
    wanted={'MASS','E','PROTON','H2O','NH4','FORMATE','ACETATE','ADDUCTS'}
    nodes=[];seen=set()
    for node in ast.parse(text).body:
        if isinstance(node,ast.Assign):
            names={t.id for t in node.targets if isinstance(t,ast.Name)}
            if names&wanted:
                assert names<=wanted;nodes.append(node);seen.update(names)
        elif isinstance(node,ast.FunctionDef) and node.name=='neutral_mass':nodes.append(node)
    assert seen==wanted and len([n for n in nodes if isinstance(n,ast.FunctionDef)])==1
    scope={'np':np};module=ast.Module(body=nodes,type_ignores=[])
    exec(compile(module,'pinned_public_neutral_mass','exec'),scope)
    return scope['neutral_mass']

if __name__=='__main__':
    import sys
    print(json.dumps(check(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None),indent=2))
