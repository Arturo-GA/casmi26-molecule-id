"""Build an isolated continuation from v3; no network, labels or model fitting."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
V3=HERE.parent/'r21_signal_confirmation_gpu_v3'

code=(V3/'recovery.py').read_text(encoding='utf-8')
code=code.replace('Audited continuation of R21 v2:', 'Audited continuation of R21 v3:')
code=code.replace("{'engine2','pubchem','ice','gl','n1'}", "{'engine1','engine2','pubchem','ice','gl','n1'}")
old='''    if index == 39:
        return code + "\\nPath('recovery_base_engine1.json').write_text(json.dumps(BASE))\\nassert n_err == 0\\n"
'''
new='''    if index == 39:
        return """import recovery
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE = recovery.restore_base(COMP)
n_err = 0
BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}
"""
'''
assert code.count(old)==1
code=code.replace(old,new)
old='''    assert index == 48
    old = "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'"
    assert code.count(old)==1
    return code.replace(old,"recovery.guard_engine_coverage(te, ENG)\\nrecovery.assert_replay(_before)")
'''
new='''    if index == 48:
        old = "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'"
        assert code.count(old)==1
        return code.replace(old,"recovery.guard_engine_coverage(te, ENG)\\nrecovery.assert_replay(_before)")
    assert index == 50
    replacements = {
        "    assert processed <= set(map(str, eng))": "    coverage = recovery.guard_engine_coverage(scope['te'], eng)\\n    recovery.assert_postflight_replay(frame)",
        "'engine2': {mid: eng[mid] for mid in sorted(processed)}": "'engine2': {mid: eng[mid] for mid in sorted(processed) if mid in eng}",
        "engine2_nonempty=sum(bool(eng[mid]['smiles']) for mid in processed),": "engine2_nonempty=sum(bool(eng.get(mid, {}).get('smiles')) for mid in processed),\\n                  engine2_coverage=coverage,",
    }
    for old, new in replacements.items():
        assert code.count(old)==1, old
        code=code.replace(old,new)
    return 'import recovery\\n'+code
'''
assert code.count(old)==1
code=code.replace(old,new)
insert='''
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

'''
code=code.replace('\ndef patch_cell(',insert+'\ndef patch_cell(')
(HERE/'recovery.py').write_text(code,encoding='utf-8')

build=(V3/'build_recovery.py').read_text(encoding='utf-8')
build=build.replace('R21_RECOVERY_V3','R21_RECOVERY_V4').replace('recovery-v3-private','recovery-v4-private').replace('Recovery v3 Private','Recovery v4 Private').replace('R21 recovery v3:', 'R21 recovery v4:')
build=build.replace('(32,34,39,41,48)', '(32,34,39,41,48,50)')
needle="copy(OLD/'diagnosis/engine2_coverage_audit.json',CACHE/'engine2_coverage_audit.json')"
extra="""V3=HERE.parent/'r21_signal_confirmation_gpu_v3'
copy(V3/'output/recovery_base_engine1.json',CACHE/'recovery_base_engine1.json')
copy(V3/'output/recovery_replay_audit.json',CACHE/'recovery_replay_audit_v3.json')
copy(V3/'output/submission.csv',CACHE/'postflight_submission_v3.csv')
"""
assert build.count(needle)==1
build=build.replace(needle,extra+needle)
build=build.replace('estimated_R21_minutes=[60,120]','estimated_R21_minutes=[30,90]')
build=build.replace('prior_failed_scientific_seconds=10662.504959524','prior_failed_scientific_seconds=13143.422506029')
build=build.replace("original_kernel_version=2", "original_kernel_version=3")
# Fail closed if the second recovered boundary does not match, too.
needle="    integrity['recovery_replay']=replay"
extra="""    postflight=json.loads((root/'recovery_postflight_replay.json').read_text())
    if postflight.get('status')!='PASS_EXACT_REPLAY' or postflight.get('queries')!=480 or postflight.get('changed_rankings')!=0:faults.append('recovery_postflight_replay_failed')
    integrity['recovery_postflight_replay']=postflight
"""
assert build.count(needle)==1
build=build.replace(needle,extra+needle)
(HERE/'build_recovery.py').write_text(build,encoding='utf-8')

check=(V3/'check_recovery.py').read_text(encoding='utf-8')
check=check.replace("rec.channel('engine2',comp);rec.channel('pubchem',comp)","rec.channel('engine2',comp);rec.channel('pubchem',comp);rec.restore_base(comp)")
check=check.replace("{'32','34','39','41','48'}", "{'32','34','39','41','48','50'}")
check=check.replace("'PASS; remote recomputation must independently match before continuation'", "'PASS; remote cache-fusion replay must match at both480-query boundaries'")
(HERE/'check_recovery.py').write_text(check,encoding='utf-8')
print('Prepared isolated v4 source. Not built, uploaded or launched.')
