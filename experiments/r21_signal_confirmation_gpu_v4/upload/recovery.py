"""Audited continuation of R21 v3: reuse unchanged channels; keep all queries."""
import ast
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('R21_RECOVERY_ROOT', Path(__file__).parent/'recovery_cache'))
EVENTS = {}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))

def equivalent(left, right):
    # Ignore dict insertion order only. Spectra, candidates and all numbers must agree.
    return json.dumps(left, sort_keys=True, separators=(',', ':'), allow_nan=True) == json.dumps(right, sort_keys=True, separators=(',', ':'), allow_nan=True)

def neutral_mass(mz, adduct):
    nodes = ast.parse((ROOT/'pv.py').read_text(encoding='utf-8')).body
    names = {'MASS','E','PROTON','H2O','NH4','FORMATE','ACETATE','ADDUCTS'}
    selected = [n for n in nodes if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    selected += [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == 'neutral_mass']
    scope = {'np': np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), 'frozen_adduct_arithmetic', 'exec'), scope)
    return scope['neutral_mass'](mz, adduct)

def validate_coverage(query, engine):
    audit = read('engine2_coverage_audit.json')
    assert audit['status'] == 'PASS_EXPLAINED_ZERO_CANDIDATES' and audit['query_answers_read'] is False
    ids = set(query.molecule_id.astype(str))
    assert len(ids) == audit['queries'] == 480
    assert set(engine) <= ids and all(v.get('smiles') and len(v['smiles']) == len(v['keys']) for v in engine.values())
    masses = []
    for name in ('coco_mass.npy','bio_mass.npy','pubchemlite_mass.npy','training_exact_masses.npy'):
        path = ROOT/'mass_catalogues'/name
        assert sha(path) == audit['hashes'][name], name
        arr = np.load(path); masses.append(np.sort(arr[np.isfinite(arr)].astype(float)))
    expected = []
    for mid, sub in query.groupby('molecule_id', sort=True):
        nm = neutral_mass(sub.precursor_mz.to_numpy(dtype=float), sub.adduct.to_numpy(dtype=str))
        nm = nm[np.isfinite(nm)]
        assert len(nm), 'Unexpected unparseable adduct: '+str(mid)
        target = float(np.median(nm))
        count = sum(int(np.searchsorted(a, target*(1+30e-6), side='right')-np.searchsorted(a, target*(1-30e-6))) for a in masses)
        if count == 0:
            expected.append(str(mid))
    missing = sorted(ids-set(engine))
    assert missing == expected == audit['expected_absent_ids'], ('Unexplained missing Engine2 predictions',missing,expected)
    return dict(status='PASS_DOCUMENTED_ABSTENTION', queries=len(ids), engine2_covered=len(engine),
                expected_abstentions=missing, removed_queries=0, fabricated_predictions=0,
                note='All 480 remain in evaluation; abstention is not counted as Engine2 coverage.')

def channel(name, comp):
    query_path = Path(comp)/'test.parquet'
    audit = read('engine2_coverage_audit.json')
    assert sha(query_path) == audit['hashes']['queries'], 'Query bytes differ from failed v2'
    query = pd.read_parquet(query_path)
    if name == 'engine2':
        value = read('eng_lists.json')
        result = validate_coverage(query, value)
        Path('engine2_coverage_status.json').write_text(json.dumps(result, indent=2))
    else:
        assert name == 'pubchem'
        value = read('pc_lists.json')
        assert set(value) == set(query.molecule_id.astype(str))
    EVENTS[name] = dict(reused=True, queries=len(value))
    print('REUSED VERIFIED', name, len(value), flush=True)
    return value

def benign_rejection(message):
    text = str(message)
    return text.startswith(('smiles rejected (inchi round trip):',
                            'smiles rejected (element outside VALID_ATOM_NUM):',
                            "smiles rejected (elements ['Sn']):"))

def check_meta(meta):
    assert meta.get('status') == 'ok', meta.get('status')
    assert not meta.get('error') and not meta.get('n_pred_fail',0) and not meta.get('n_feat_fail',0)
    assert meta.get('returncode',0) in (0,None)
    assert all(benign_rejection(e) for e in meta.get('errors',[])), meta.get('errors')

def restore_scores(stage, items, workdir):
    assert stage in ('ice','gl')
    directory = stage+'_work'
    recorded = read(directory+'/'+stage+'_in.json')
    assert equivalent(items, recorded), stage+' cache input mismatch; no approximate reuse'
    meta = read(directory+'/'+stage+'_out.json.meta.json'); check_meta(meta)
    output = read(directory+'/'+stage+'_out.json')
    assert set(output) == {str(x['mid']) for x in items}
    dest = Path(workdir); dest.mkdir(parents=True, exist_ok=True)
    for name in (stage+'_in.json',stage+'_out.json',stage+'_out.json.meta.json'):
        shutil.copyfile(ROOT/directory/name, dest/name)
    EVENTS[stage] = dict(reused=True, exact_input_match=True, queries=len(items), original_meta=meta)
    print('REUSED VERIFIED', stage, len(items), flush=True)
    return output

def restore_n1(items, workdir):
    assert equivalent(items, read('n1_work/n1_in.json')), 'N1 cache input mismatch'
    meta = read('n1_work/n1_out.json.meta.json'); check_meta(meta)
    output = read('n1_work/n1_out.json')
    done = set(meta.get('done') or [])
    assert done == {str(x['mid']) for x in items} == set(output)
    dest = Path(workdir); dest.mkdir(parents=True, exist_ok=True)
    for name in ('n1_in.json','n1_out.json','n1_out.json.meta.json'):
        shutil.copyfile(ROOT/'n1_work'/name, dest/name)
    EVENTS['n1'] = dict(reused=True, exact_input_match=True, queries=len(items), original_meta=meta)
    print('REUSED VERIFIED N1', len(items), flush=True)
    return output, meta, done

def guard_engine_coverage(query, engine):
    result = validate_coverage(query, engine)
    Path('engine2_coverage_status.json').write_text(json.dumps(result, indent=2))
    return result

def assert_replay(before):
    old = pd.read_csv(ROOT/'baseline_submission.csv', dtype=str, keep_default_na=False)
    new = before.astype(str)
    assert old.molecule_id.is_unique and new.molecule_id.is_unique and len(old) == len(new) == 480
    assert old.set_index('molecule_id').sort_index().equals(new.set_index('molecule_id').sort_index()), 'Partial baseline differs from v2; do not continue'
    assert set(EVENTS) == {'engine1','engine2','pubchem','ice','gl','n1'}, set(EVENTS)
    report = dict(status='PASS_EXACT_REPLAY', queries=480, changed_rankings=0, events=EVENTS,
                  expected_engine2_abstentions=read('engine2_coverage_audit.json')['expected_absent_ids'],
                  all_queries_retained=True, answers_read=False,
                  old_partial_baseline_sha256=sha(ROOT/'baseline_submission.csv'))
    Path('recovery_replay_audit.json').write_text(json.dumps(report, indent=2))
    print('RECOVERY REPLAY PASS 480/480 unchanged rankings', flush=True)

def restore_base(comp):
    audit=read('engine2_coverage_audit.json')
    assert sha(Path(comp)/'test.parquet')==audit['hashes']['queries']
    checkpoint=ROOT/'recovery_base_engine1.json'
    assert sha(checkpoint)=='bb07804d7c534821070158a558a26871707faabe4763a1f4c72a7fe84ae7f455'
    prior=read('recovery_replay_audit_v3.json')
    assert prior['status']=='PASS_EXACT_REPLAY' and prior['queries']==480 and prior['changed_rankings']==0
    result=read('recovery_base_engine1.json')
    ids=set(pd.read_parquet(Path(comp)/'test.parquet',columns=['molecule_id']).molecule_id.astype(str))
    assert set(result)==ids and len(result)==480
    for value in result.values():
        assert len(value)==5 and len(value[0])==len(value[1])==len(value[3])==len(value[4])
        assert np.isfinite(value[2]) and np.isfinite(value[3]).all()
    EVENTS['engine1']=dict(reused=True,queries=len(result),checkpoint_sha256=sha(checkpoint),original_v3_replay='480/480 exact')
    shutil.copyfile(checkpoint,'recovery_base_engine1.json')
    print('REUSED VERIFIED Engine1',len(result),'queries',flush=True)
    return result

def assert_postflight_replay(frame):
    old=pd.read_csv(ROOT/'postflight_submission_v3.csv',dtype=str,keep_default_na=False)
    assert len(frame)==len(old)==480 and frame.molecule_id.is_unique and old.molecule_id.is_unique
    assert frame.set_index('molecule_id').sort_index().equals(old.set_index('molecule_id').sort_index()), 'E004 rankings differ from v3; stop'
    Path('recovery_postflight_replay.json').write_text(json.dumps(dict(status='PASS_EXACT_REPLAY',queries=480,changed_rankings=0,reference_sha256=sha(ROOT/'postflight_submission_v3.csv')),indent=2))


def patch_cell(index, code, scope):
    pins = read('cell_hashes.json')
    if str(index) not in pins:
        return code
    assert hashlib.sha256(code.encode()).hexdigest() == pins[str(index)], ('Frozen cell changed',index)
    if index == 32:
        return "import recovery\nENG = recovery.channel('engine2', COMP)\n"
    if index == 34:
        return "import recovery\nPC = recovery.channel('pubchem', COMP)\n"
    if index == 39:
        return """import recovery
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE = recovery.restore_base(COMP)
n_err = 0
BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}
"""
    if index == 41:
        tree = ast.parse(code)
        for func, replacement in [('run_ice', "recovery.restore_scores('ice', items, '/kaggle/working/ice_work')"),
                                  ('run_gl', "recovery.restore_scores('gl', gl_items, '/kaggle/working/gl_work')")]:
            matches = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr == func]
            assert len(matches)==1, (func,len(matches))
            old = ast.get_source_segment(code, matches[0])
            assert code.count(old)==1
            code = code.replace(old,replacement)
            tree = ast.parse(code)
        old = "    fin, fout = os.path.join(N1_WORK, 'n1_in.json'), os.path.join(N1_WORK, 'n1_out.json')"
        assert code.count(old)==1
        code = code.replace(old,"    return recovery.restore_n1(items, N1_WORK)\n"+old)
        return 'import recovery\n'+code+"\nassert {'ice','gl','n1'} <= set(recovery.EVENTS), 'A cache restore failed'\n"
    if index == 48:
        old = "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'"
        assert code.count(old)==1
        return code.replace(old,"recovery.guard_engine_coverage(te, ENG)\nrecovery.assert_replay(_before)")
    assert index == 50
    replacements = {
        "    assert processed <= set(map(str, eng))": "    coverage = recovery.guard_engine_coverage(scope['te'], eng)\n    recovery.assert_postflight_replay(frame)",
        "'engine2': {mid: eng[mid] for mid in sorted(processed)}": "'engine2': {mid: eng[mid] for mid in sorted(processed) if mid in eng}",
        "engine2_nonempty=sum(bool(eng[mid]['smiles']) for mid in processed),": "engine2_nonempty=sum(bool(eng.get(mid, {}).get('smiles')) for mid in processed),\n                  engine2_coverage=coverage,",
    }
    for old, new in replacements.items():
        assert code.count(old)==1, old
        code=code.replace(old,new)
    return 'import recovery\n'+code

def preflight(payload):
    queries = Path(payload)/'queries.parquet'
    audit = read('engine2_coverage_audit.json')
    assert sha(queries)==audit['hashes']['queries']
    report = validate_coverage(pd.read_parquet(queries), read('eng_lists.json'))
    for stage in ('ice','gl'):
        check_meta(read(stage+'_work/'+stage+'_out.json.meta.json'))
    check_meta(read('n1_work/n1_out.json.meta.json'))
    Path('recovery_preflight.json').write_text(json.dumps(report,indent=2))
    print('RECOVERY PREFLIGHT', json.dumps(report),flush=True)

if __name__ == '__main__':
    preflight(Path(sys.argv[1]))
