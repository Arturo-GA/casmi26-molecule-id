import ast,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
parts=['PROTOCOL.txt','model.py','evaluation.py','runtime.py']
source='"""'+(HERE/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""\n'+'\n'.join((HERE/n).read_text(encoding='utf-8') for n in parts[1:])
ast.parse(source);(HERE/'kernel.py').write_bytes(source.encode('utf-8'))
paths=[HERE/n for n in parts]+[HERE/'prepare.py',HERE/'prepare_external.py',HERE/'input_external/manifest.json',
    ROOT/'experiments/r11_physical_controls_local_gpu/kernel.py',ROOT/'experiments/r8_physical_evidence_gpu/upload/r6_frozen.py',
    ROOT/'experiments/r6_multiview_transfer_gpu/upload/input_manifest.json',ROOT/'experiments/r8_physical_evidence_gpu/upload/r8_manifest.json']
for seed in (8601,8602,8603):
    paths.extend([ROOT/f'experiments/r6_multiview_transfer_gpu/remote_output/model_late_{seed}.pt',
        ROOT/f'experiments/r8_physical_evidence_gpu/remote_output/model_differential_{seed}.pt',
        ROOT/f'experiments/r11_physical_controls_local_gpu/cache/{seed}/base.npy',ROOT/f'experiments/r11_physical_controls_local_gpu/cache/{seed}/READY.json',
        ROOT/f'experiments/r11_physical_controls_local_gpu/results/evaluation_differential_{seed}.npz'])
manifest=dict(experiment='R13-MOLECULAR-FAMILIES',kernel_sha256=sha(HERE/'kernel.py'),pins={str(p.relative_to(ROOT)):sha(p) for p in paths},models=12,seeds=[8601,8602,8603])
(HERE/'build_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(manifest['kernel_sha256'])
