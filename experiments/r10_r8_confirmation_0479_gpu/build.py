"""Assemble versioned sources and audited weights; no notebook execution."""
import ast,hashlib,json,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];UP=HERE/'upload';UP.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def functions(path,names):
    s=Path(path).read_text(encoding='utf-8');tree=ast.parse(s);nodes={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    return '\n\n'.join(ast.get_source_segment(s,nodes[name]) for name in names)+'\n'
def write(name,s):ast.parse(s);(UP/name).write_text(s,encoding='utf-8',newline='\n')

public=ROOT/'research/review_20261101/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill.ipynb'
shutil.copyfile(public,UP/'public_0479.ipynb')
frozen=json.loads((ROOT/'research/review_20261101/alexchilton/extracted/cell_10_13_FROZEN_B64.txt').read_text(encoding='utf-8'))
write('rdkit_bootstrap.py',''.join(frozen['cells'][2]['source']))
helpers='import numpy as np\nfrom rdkit import Chem\nV=4\n'
helpers+=functions(ROOT/'experiments/r3_graph_residual_gpu/pack.py',['graph'])
helpers+=functions(ROOT/'experiments/r6_multiview_transfer_gpu/prepare.py',['ce','choose_views'])
write('pack_helpers.py',helpers)
write('r8_head.py','import torch\nfrom torch import nn\n'+functions(ROOT/'experiments/r8_physical_evidence_gpu/model.py',['Head']))
shutil.copyfile(ROOT/'experiments/r6_multiview_transfer_gpu/kernel.py',UP/'r6_frozen.py')
shutil.copyfile(ROOT/'experiments/r1_energy_isomers/fragment_engine.py',UP/'fragment_engine.py')
shutil.copyfile(ROOT/'tools/metric_key.py',UP/'metric_key.py')
source=(ROOT/'experiments/r8_physical_evidence_gpu/extract_gpu.py').read_text(encoding='utf-8')
source=source[:source.index("    (UP/'PROTOCOL.txt')")]
source=source.replace('import hashlib,json,time','import hashlib,json,time,sys')
source=source.replace("HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu';CACHE=HERE/'cache';UP=HERE/'upload'", "HERE=Path(sys.argv[1]);R6=HERE;CACHE=HERE;UP=HERE")
for name in ('arrays.npz','molecules.json','panel.json'):source=source.replace("R6/'upload/"+name+"'","HERE/'"+name+"'")
source+='    (HERE/"physical_audit.json").write_text(json.dumps(dict(status="PASS",cpu_gpu_boolean_matches=checked,queries=len(panel),candidate_rows=n,peak_gpu_memory_gib=peak_memory,seconds=time.monotonic()-START),indent=2))\n'
source+="if __name__=='__main__':main()\n"
write('physical_gpu.py',source)
for name in ('public_adapter.py','pack_inference.py','score_r8.py','evaluate.py','preflight_gpu.py','PROTOCOL.txt','SOURCES.txt'):
    shutil.copyfile(HERE/name,UP/name)
weights={}
for arm in ('coverage','differential','scrambled'):
    for seed in (8601,8602,8603):
        name=f'model_{arm}_{seed}.pt';src=ROOT/'experiments/r8_physical_evidence_gpu/remote_output'/name;shutil.copyfile(src,UP/name);weights[name]=sha(src)
for seed in (8601,8602,8603):
    name=f'model_late_{seed}.pt';weights[name]=sha(ROOT/'experiments/r6_multiview_transfer_gpu/remote_output'/name)
panel=json.loads((UP/'panel_manifest.json').read_text(encoding='utf-8')) if (UP/'panel_manifest.json').exists() else {}
manifest=dict(experiment='R10-R8-CONFIRMATION-0479',files={p.name:sha(p) for p in sorted(UP.iterdir()) if p.is_file() and p.name not in ('launch_manifest.json','dataset-metadata.json')},weights=weights,panel_counts=panel.get('selected'),kernel_sha256=sha(HERE/'kernel.py'),public_url='https://www.kaggle.com/code/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill',independent_confirmation=True,competition_submission=False)
(UP/'launch_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(UP/'dataset-metadata.json').write_text(json.dumps(dict(id='jarturo/casmi26-r10-confirmation-private-inputs',title='CASMI26 R10 Frozen R8 Confirmation Private Inputs',licenses=[dict(name='other')]),indent=2),encoding='utf-8')
metadata=json.loads((public.parent/'kernel-metadata.json').read_text(encoding='utf-8'))
keep=dict(id='jarturo/casmi26-r10-r8-confirmation-over-midx-0479-gpu',title='CASMI26 R10 R8 Confirmation over MIDX 0479 GPU',code_file='kernel.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
    dataset_sources=metadata['dataset_sources']+['jarturo/casmi26-r10-confirmation-private-inputs'],kernel_sources=['jarturo/casmi26-r6-multiview-transfer-long-gpu'],competition_sources=metadata['competition_sources'],model_sources=[])
(HERE/'kernel-metadata.json').write_text(json.dumps(keep,indent=2),encoding='utf-8')
print(json.dumps(dict(files=len(manifest['files']),bytes=sum(p.stat().st_size for p in UP.iterdir() if p.is_file()),panel=manifest['panel_counts'],kernel_sha256=manifest['kernel_sha256'])))
