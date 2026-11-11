"""Freeze deployment-only inputs; append a family overlay to the exact public notebook."""
import ast, copy, hashlib, json, shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; UP=HERE/'upload';UP.mkdir(exist_ok=True)
R13=ROOT/'experiments/r13_molecular_families_local_gpu';R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
PUBLIC=ROOT/'research/review_20261101/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill.ipynb'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def extract(path,names):
    s=Path(path).read_text(encoding='utf-8');tree=ast.parse(s)
    nodes={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    return '\n\n'.join(ast.get_source_segment(s,nodes[n]) for n in names)+'\n'
def write(name,s):
    ast.parse(s);(UP/name).write_text(s,encoding='utf-8',newline='\n')

assert sha(PUBLIC)=='913f882eff939fe4d63021eb314155279e26a2f1734882545e3d9bcd089cc3e2'
for name in ('family_rank.py','pack.py','score.py','finalize.py'):shutil.copyfile(HERE/name,UP/name)
helpers='import numpy as np\nV=4\n'+extract(ROOT/'experiments/r6_multiview_transfer_gpu/prepare.py',['ce','choose_views'])
write('pack_helpers.py',helpers)
packer=(R10/'pack_inference.py').read_text()
tree=ast.parse(packer);ad=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ADDUCTS' for t in n.targets))
write('pack_views.py','import numpy as np\nfrom pack_helpers import ce,choose_views\n'+ast.get_source_segment(packer,ad)+'\n'+extract(R10/'pack_inference.py',['pack_views']))
shutil.copyfile(ROOT/'experiments/r8_physical_evidence_gpu/upload/r6_frozen.py',UP/'r6_frozen.py')
for name in ('prior.json',):shutil.copyfile(R13/'results'/name,UP/name)
shutil.copyfile(R13/'input_external/vocabulary.json',UP/'vocabulary.json')
for seed in (8601,8602,8603):
    for name in ('families','structure'):shutil.copyfile(R13/'results'/f'model_{name}_{seed}.pt',UP/f'model_{name}_{seed}.pt')
# Everything uploaded is explicit: no benchmark labels, queries, scores or private test results.
allowed={'family_rank.py','pack.py','score.py','finalize.py','pack_helpers.py','pack_views.py','r6_frozen.py','prior.json','vocabulary.json'}
allowed|={f'model_{name}_{seed}.pt' for seed in (8601,8602,8603) for name in ('families','structure')}
assert {p.name for p in UP.iterdir() if p.is_file()}<=allowed|{'manifest.json','dataset-metadata.json','SOURCES.txt'}
(UP/'SOURCES.txt').write_text('Base: https://www.kaggle.com/code/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill\n'+
    'R6: our official-data spectral encoders; R13: our frozen family heads.\n'+
    'External family training: Luca Cappelletti et al., Zenodo 20042904, CC-BY-4.0.\n'+
    'Known NIST-tagged records excluded. Computational annotations are not curated truth.\n'+
    'No R10 benchmark labels or queries included. No public gain asserted.\n',encoding='utf-8')
allowed.add('SOURCES.txt')
manifest=dict(experiment='R14-PUBLIC-BASE-FAMILIES',files={n:sha(UP/n) for n in sorted(allowed)},
    r6_weights={f'model_late_{s}.pt':sha(ROOT/f'experiments/r6_multiview_transfer_gpu/remote_output/model_late_{s}.pt') for s in (8601,8602,8603)},
    public_source_sha256=sha(PUBLIC),family_weight=.05,library_protection=.90,labels_in_payload=False,
    public_score_claimed_by_author=.479,public_score_personally_reproduced=False,public_gain_validated=False)
(UP/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(UP/'dataset-metadata.json').write_text(json.dumps(dict(id='jarturo/casmi26-r14-family-inference-private',title='CASMI26 R14 Family Inference Private Weights',licenses=[dict(name='other')]),indent=2),encoding='utf-8')
nb=json.loads(PUBLIC.read_text(encoding='utf-8')); source_cells=copy.deepcopy(nb['cells'])
def cell(kind,source):
    result=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':result.update(execution_count=None,outputs=[])
    return result
intro='''# R14 · MIDX 0.479 + frozen molecular families

Experimental integration requested by Arturo. The original public notebook is preserved below.
Its author reports 0.479; this is not a locally reproduced score or 47.9% top-1 accuracy.
R13 families improved external-panel MRR only slightly and did not beat the metadata control.
Transfer to this public base is unconfirmed. No R10 results are used here.

`submission_base.csv` preserves the public output. `submission.csv` applies a fixed 0.05
family rank-fusion weight. Strong reference matches (library_max >= 0.90), unsupported
queries and unsupported candidate slots are protected. Candidate membership never changes.
The family output is similarity, not a calibrated probability of identifying the molecule.
'''
bootstrap='''import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
'''
tail=(HERE/'notebook_tail.py').read_text(encoding='utf-8');ast.parse(tail)
nb['cells']=[cell('markdown',intro),cell('code',bootstrap)]+source_cells+[cell('markdown','## Frozen family integration\nIndependent subprocesses keep the public base and the family encoder isolated.\n'),cell('code',tail)]
for c in nb['cells']:
    if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None;ast.parse(''.join(c['source']))
(HERE/'r14_public_base_families.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
for original,adapted in zip(source_cells,nb['cells'][2:2+len(source_cells)]):assert original['source']==adapted['source']
original_meta=json.loads((PUBLIC.parent/'kernel-metadata.json').read_text())
# Never inherit the upstream owner's numeric kernel id or publishing metadata.
meta=dict(id='jarturo/casmi26-r14-midx-0479-frozen-families-gpu',title='CASMI26 R14 MIDX 0479 Frozen Families GPU',
            code_file='r14_public_base_families.ipynb',kernel_type='notebook',language='python',
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
            dataset_sources=original_meta['dataset_sources']+['jarturo/casmi26-r14-family-inference-private'],
            kernel_sources=['jarturo/casmi26-r6-multiview-transfer-long-gpu'],
            competition_sources=original_meta['competition_sources'],model_sources=[])
assert 'id_no' not in meta and meta['id'].startswith('jarturo/')
(HERE/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
(HERE/'build_audit.json').write_text(json.dumps(dict(status='PASS',public_code_cells_unchanged=True,
    notebook_sha256=sha(HERE/'r14_public_base_families.ipynb'),payload_manifest_sha256=sha(UP/'manifest.json'),
    payload_files=len(allowed),payload_bytes=sum((UP/n).stat().st_size for n in allowed),labels_in_payload=False),indent=2),encoding='utf-8')
print((HERE/'build_audit.json').read_text())
