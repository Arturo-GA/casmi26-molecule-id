import ast,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
evaluation=(P.parent/'r6_multiview_transfer_gpu/evaluation.py').read_text(encoding='utf-8')
bootstrap=evaluation[:evaluation.index('def aggregate(')]
source='"""'+(P/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""\n'+(P/'model.py').read_text(encoding='utf-8')+'\n'+bootstrap+'\n'+(P/'runtime.py').read_text(encoding='utf-8')
ast.parse(source);(P/'kernel.py').write_bytes(source.encode())
manifest=dict(kernel_sha256=hashlib.sha256(source.encode()).hexdigest(),files={name:hashlib.sha256((P/name).read_bytes()).hexdigest() for name in ('PROTOCOL.txt','model.py','runtime.py')})
(P/'build_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
metadata=dict(id='jarturo/casmi26-r9-acquisition-robustness-gpu',title='CASMI26 R9 Acquisition Robustness GPU',code_file='kernel.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
    dataset_sources=['jarturo/casmi26-r6-multiview-transfer-inputs','jarturo/casmi26-r7-peak-motif-inputs'],kernel_sources=['jarturo/casmi26-r6-multiview-transfer-long-gpu'],competition_sources=[],model_sources=[])
(P/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print(manifest['kernel_sha256'])
