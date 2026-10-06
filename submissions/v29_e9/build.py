"""Build V29 load probe and bounded experimental run, preserving source attribution."""
import json,pathlib,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[2];HERE=pathlib.Path(__file__).parent
SRC=ROOT/'research/top_solutions/wangpenghua'
nb=json.loads((SRC/'casmi26-v29-fusion-pop-glmh.ipynb').read_text(encoding='utf-8'))
code='\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
compile(code,'v29','exec')
def replace(s,a,b):
    assert s.count(a)==1,(a[:100],s.count(a))
    return s.replace(a,b)
code=replace(code,"glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)","glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True)")
code=replace(code,"print(r.stdout[-500:], r.stderr[-500:])","print(r.stdout[-500:], r.stderr[-500:]); r.check_returncode()")
code=replace(code,"import rdkit; print('rdkit', rdkit.__version__)","import rdkit; print('rdkit', rdkit.__version__); assert rdkit.__version__ == '2026.03.3'")
compat='''
# Isolated simulator package: keep RDKit 2025.3.6 semantics and match the Python ABI.
import shutil
_original_ice = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
_sim_pkg = '/kaggle/working/ice_compatible'
shutil.copytree(_original_ice, _sim_pkg, dirs_exist_ok=True)
_wheel_dir = os.path.join(_sim_pkg, 'wheels')
_rdkit_wheels = glob.glob(os.path.join(_wheel_dir, 'rdkit*'))
if not any(tag+'-'+tag in os.path.basename(w) for w in _rdkit_wheels):
    _replacement = find('rdkit-2025.3.6-'+tag+'-'+tag+'-*.whl')
    for w in _rdkit_wheels:
        os.remove(w)
    shutil.copyfile(_replacement, os.path.join(_wheel_dir, os.path.basename(_replacement)+'.ice'))
assert any(tag+'-'+tag in os.path.basename(w) for w in glob.glob(os.path.join(_wheel_dir,'rdkit*')))
print('SIMULATOR_ABI_OK', sys.version, _wheel_dir, flush=True)
'''
code=replace(code,"##NEVER",'') if False else code
code=replace(code,"# SMOKE switch:",compat+"\n# SMOKE switch:")
code=replace(code,"ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))","ICE_PKG = _sim_pkg")
# Fail closed: a written CSV is insufficient if one of the channels silently failed.
code=replace(code,"print('engine lists', len(ENG), f'{time.time()-_t0:.0f}s')","print('engine lists', len(ENG), f'{time.time()-_t0:.0f}s'); assert ENG, 'SECOND_ENGINE_EMPTY'") if "print('engine lists', len(ENG), f'{time.time()-_t0:.0f}s')" in code else code
checks='''
assert ENG, 'SECOND_ENGINE_EMPTY'
assert PC, 'PUBCHEM_EMPTY'
assert n_err == 0, ('MAIN_ENGINE_ERRORS', n_err)
_sim_checks = {}
for _name, _path in [('iceberg','ice_work/ice_out.json.meta.json'),('glacier','gl_work/gl_out.json.meta.json')]:
    _meta = json.load(open('/kaggle/working/'+_path))
    assert _meta.get('n_scored',0)>0, (_name, _meta)
    assert _meta.get('status') not in ('error','init'), (_name, _meta)
    _sim_checks[_name] = _meta
json.dump(dict(status='PASS',python=sys.version,rdkit=rdkit.__version__,queries=len(mols),engine2=len(ENG),pubchem=len(PC),simulators=_sim_checks),open('load_validation.json','w'),indent=2)
print('ALL_COMPONENTS_LOAD_PASS',flush=True)
'''
for probe in [True,False]:
    if probe and (HERE/'load_probe/kernel.py').exists():continue
    current=code
    current=replace(current,"SMOKE_N = 12","SMOKE_N = 2")
    if probe:
        current=replace(current,"if not IS_RERUN:","if True:")
        # This is only a load/inference probe, never a competition submission.
        current=replace(current,"1.0, 4000","1.0, 300")
    current+='\n'+checks
    if not probe and (HERE/'rerank.py').exists():
        current+='\nopen("/kaggle/working/e9_evidence.py","w").write('+repr((HERE/'evidence.py').read_text())+')\n'
        current+='\n'+(HERE/'rerank.py').read_text()
    out=HERE/('load_probe' if probe else 'experiment');out.mkdir(parents=True,exist_ok=True)
    compile(current,str(out/'kernel.py'),'exec');(out/'kernel.py').write_text(current,encoding='utf-8')
    meta=json.loads((SRC/'kernel-metadata.json').read_text())
    for key in ['id_no','keywords','docker_image','machine_shape']:meta.pop(key,None)
    slug='casmi26-v29-load-probe' if probe else 'casmi26-v29-parsimony-e9'
    meta.update(id='jarturo/'+slug,title=slug,code_file='kernel.py',kernel_type='script',is_private=True,enable_gpu=True)
    meta['dataset_sources'].append('jarturo/casmi-simulator-rdkit-202536-py313')
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    print(out,'sha256',hashlib.sha256(current.encode()).hexdigest())
