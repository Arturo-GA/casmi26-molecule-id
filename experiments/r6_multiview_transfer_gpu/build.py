"""Build an auditable self-contained Kaggle script; never pushes automatically."""
import ast,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
r3path=HERE.parent/'r3_graph_residual_gpu/kernel.py';r3=r3path.read_text(encoding='utf-8')
graph=r3[r3.index('class GraphEncoder(nn.Module):'):r3.index('class Model(nn.Module):')]
graph=graph.replace('512','768').replace('range(5)','range(6)').replace('zeros(5)','zeros(6)')
safe_path=HERE.parent/'r3_graph_residual_gpu/safe_amp_step.py';safe=safe_path.read_text(encoding='utf-8')
safe=safe[safe.index('def optimizer_step('):safe.index('def regression_check():')]
paths=[HERE/'PROTOCOL.txt',HERE/'model.py',HERE/'training.py',HERE/'evaluation.py',r3path,safe_path]
source='"""'+(HERE/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""\n'+(HERE/'model.py').read_text(encoding='utf-8')+'\n'+graph+'\n'+safe+'\n'+(HERE/'training.py').read_text(encoding='utf-8')+'\n'+(HERE/'evaluation.py').read_text(encoding='utf-8')
ast.parse(source);(HERE/'kernel.py').write_bytes(source.encode('utf-8'))
manifest=dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},kernel_sha256=hashlib.sha256(source.encode()).hexdigest())
(HERE/'build_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
metadata=dict(id='jarturo/casmi26-r6-multiview-transfer-long-gpu',title='CASMI26 R6 Multiview Transfer Long GPU',code_file='kernel.py',language='python',kernel_type='script',
    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,dataset_sources=['jarturo/casmi26-r6-multiview-transfer-inputs'],competition_sources=[],kernel_sources=[],model_sources=[])
(HERE/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print(manifest['kernel_sha256'])
