"""Reuse audited R7 scheduling/checkpoint code with explicit bounded changes."""
import ast,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent;R7=P.parent/'r7_peak_motif_residual_gpu'
def functions(path,names):
    source=path.read_text(encoding='utf-8');tree=ast.parse(source)
    found={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    return '\n\n'.join(found[n] for n in names)+'\n'
common=functions(R7/'model.py',['objective','step']).replace('+.5*F.cross_entropy(local,target)','+.25*F.cross_entropy(local,target)')
runtime=functions(R7/'runtime.py',['snapshot','fit','probe','training_worker','evaluation_worker'])
assert 'epochs=min(16,' in runtime and 'models=6,' in runtime
runtime=runtime.replace('epochs=min(16,','epochs=min(24,').replace('models=6,','models=9,').replace('hard_timeout_seconds=21600','hard_timeout_seconds=10800')
r6=(P.parent/'r6_multiview_transfer_gpu/evaluation.py').read_text(encoding='utf-8');bootstrap=r6[:r6.index('def aggregate(')]
source='"""'+(P/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""\n'+(P/'model.py').read_text(encoding='utf-8')+'\n'+common+'\n'+runtime+'\n'+bootstrap+'\n'+(P/'evaluation.py').read_text(encoding='utf-8')
ast.parse(source);(P/'kernel.py').write_bytes(source.encode())
manifest=dict(kernel_sha256=hashlib.sha256(source.encode()).hexdigest(),files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (P/'model.py',P/'evaluation.py',P/'PROTOCOL.txt',R7/'model.py',R7/'runtime.py')})
(P/'build_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
metadata=dict(id='jarturo/casmi26-r8-physical-evidence-gpu',title='CASMI26 R8 Physical Evidence GPU',code_file='kernel.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
    dataset_sources=['jarturo/casmi26-r6-multiview-transfer-inputs','jarturo/casmi26-r8-physical-evidence-inputs'],kernel_sources=['jarturo/casmi26-r6-multiview-transfer-long-gpu'],competition_sources=[],model_sources=[])
(P/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print(manifest['kernel_sha256'])
