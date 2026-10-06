"""Build a single-file offline Kaggle kernel from the downloaded control."""
import json,hashlib,ast
from pathlib import Path
from rdkit import RDLogger
from group_engine import decompose_groups
RDLogger.DisableLog('rdApp.*')
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
manifest=json.loads((ROOT/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules']
catalog_path=HERE/'groups.json'
if catalog_path.exists():groups=json.loads(catalog_path.read_text())
else:
    group_set={'*[H]'}
    for i,r in enumerate(x for x in manifest if x['split']=='train'):
        for core,group,nc,ng in decompose_groups(r['smiles'],virtual_h=False):group_set.add(group)
        if i%1000==0:print('Group catalog train identities',i,'groups',len(group_set),flush=True)
    groups=sorted(group_set);catalog_path.write_text(json.dumps(groups,indent=2),encoding='utf-8')
control=(ROOT/'submissions/control_snapshot/casmi26-analog-retrieval-cpu.py').read_text(encoding='utf-8')
source=control
start=source.index('def ensure_rdkit():');end=source.index('\n\n# ---',start)
installer='''def ensure_rdkit():
    import importlib.metadata
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    try:
        current=importlib.metadata.version('rdkit')
    except importlib.metadata.PackageNotFoundError:
        current=None
    if current not in ['2026.3.3','2026.03.3']:
        supported=set(sys_tags());compatible=[]
        for wheel in glob.glob('/kaggle/input/**/rdkit-*.whl',recursive=True):
            try:
                name,version,build,tags=parse_wheel_filename(os.path.basename(wheel))
                if str(version)=='2026.3.3' and supported.intersection(tags):compatible.append(wheel)
            except Exception:pass
        if not compatible:raise RuntimeError('No compatible offline RDKit2026.3.3 wheel for '+sys.version)
        target='/kaggle/working/rdkit_runtime'
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',target,sorted(compatible)[0]],check=True)
        sys.path.insert(0,target)
    import rdkit
    if rdkit.__version__!='2026.03.3':raise RuntimeError('Unexpected RDKit '+rdkit.__version__)
    log('RDKit verified '+rdkit.__version__+'; Python '+sys.version.split()[0])
    return True
'''
source=source[:start]+installer+source[end:]
needle='    diag["best_analog"] = analogs[0][1] if analogs else 0.0'
assert source.count(needle)==1
source=source.replace(needle,needle+'\n    diag["_analogs"] = analogs[:25]')
source=source.replace('    preds, diags = {}, []','    preds, diags, control_preds = {}, [], {}\n    generator = SmallGroupGenerator(SMALL_GROUP_CATALOG)')
needle='        preds[q["molecule_id"]] = ";".join(str(pool["smiles"][i]) for i in ranked)'
assert source.count(needle)==1
source=source.replace(needle,'''        baseline = [str(pool["smiles"][i]) for i in ranked]
        control_preds[q["molecule_id"]] = ";".join(baseline)
        analogs = diag.pop("_analogs", [])
        augmented, generation_diag = generator.augment(q["mass"], baseline, analogs, pool, diag.get("best_direct",0))
        diag.update(generation_diag)
        preds[q["molecule_id"]] = ";".join(augmented)''')
needle='    sub.to_csv(os.path.join(out_dir, "submission.csv"), index=False)'
assert source.count(needle)==1
source=source.replace(needle,'''    validate_submission(sub, pd.read_csv(sample_path))
    sub.to_csv(os.path.join(out_dir, "submission.csv"), index=False)
    control_sub = sub.copy()
    control_sub["smiles"] = [control_preds.get(m, fallback) for m in control_sub["molecule_id"]]
    validate_submission(control_sub, pd.read_csv(sample_path))
    control_sub.to_csv(os.path.join(out_dir, "submission_control.csv"), index=False)''')
marker='if __name__ == "__main__":\n    main()'
assert source.count(marker)==1
source=source.replace(marker,'')
validator='''
def validate_submission(sub,sample):
    from rdkit import Chem
    if list(sub.columns)!=['molecule_id','smiles']:raise ValueError('Unexpected submission columns')
    if sub.molecule_id.duplicated().any() or sub.isna().any().any():raise ValueError('Missing or duplicate rows')
    if sub.molecule_id.tolist()!=sample.molecule_id.tolist():raise ValueError('Submission IDs/order mismatch')
    for smiles in sub.smiles:
        candidates=smiles.split(';')
        if not 1<=len(candidates)<=25:raise ValueError('Invalid candidate count')
        if any(not s or Chem.MolFromSmiles(s) is None for s in candidates):raise ValueError('Invalid candidate SMILES')
'''
source+='\n'+(HERE/'group_engine.py').read_text(encoding='utf-8')
source+='\nSMALL_GROUP_CATALOG = '+repr(groups)+'\n'+validator+'\n'+marker+'\n'
ast.parse(source)
(HERE/'kernel.py').write_text(source,encoding='utf-8')
metadata=json.loads((ROOT/'submissions/control_snapshot/kernel-metadata.json').read_text())
metadata={k:v for k,v in metadata.items() if k not in ['id_no','docker_image','machine_shape','keywords']}
metadata.update(id='jarturo/casmi26-small-group-generation-e7-cpu',title='CASMI26 small group generation E7 CPU',code_file='kernel.py',enable_gpu=False,enable_internet=False)
metadata['dataset_sources'].append('jarturo/casmi-rdkit-2026033-py313')
(HERE/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
provenance=dict(control_sha256=hashlib.sha256((ROOT/'submissions/control_snapshot/casmi26-analog-retrieval-cpu.py').read_bytes()).hexdigest(),kernel_sha256=hashlib.sha256((HERE/'kernel.py').read_bytes()).hexdigest(),groups=len(groups),catalog_source='E1 train identities only, no query-derived fragment selection',gpu=False)
(HERE/'build_manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
print(json.dumps(provenance,indent=2))
