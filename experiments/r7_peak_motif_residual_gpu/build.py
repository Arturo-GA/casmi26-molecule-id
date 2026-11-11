"""Produce a standalone script; no uploading or execution side effects."""
import ast,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
r6_eval=(HERE.parent/'r6_multiview_transfer_gpu/evaluation.py').read_text(encoding='utf-8')
bootstrap=r6_eval[:r6_eval.index('def aggregate(')]
source='"""'+(HERE/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""\n'
for name in ('model.py','runtime.py'):source+='\n'+(HERE/name).read_text(encoding='utf-8')
source+='\n'+bootstrap+'\n'+(HERE/'evaluation.py').read_text(encoding='utf-8')
ast.parse(source);(HERE/'kernel.py').write_bytes(source.encode('utf-8'))
manifest=dict(kernel_sha256=hashlib.sha256(source.encode()).hexdigest(),
    files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('PROTOCOL.txt','model.py','runtime.py','evaluation.py')})
(HERE/'build_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
metadata=dict(id='jarturo/casmi26-r7-peak-motif-residual-gpu',title='CASMI26 R7 Peak Motif Residual GPU',code_file='kernel.py',language='python',kernel_type='script',
    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
    dataset_sources=['jarturo/casmi26-r6-multiview-transfer-inputs','jarturo/casmi26-r7-peak-motif-inputs'],
    kernel_sources=['jarturo/casmi26-r6-multiview-transfer-long-gpu'],competition_sources=[],model_sources=[])
(HERE/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print(manifest['kernel_sha256'])
