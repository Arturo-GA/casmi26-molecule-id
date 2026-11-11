"""Build two standalone scripts from audited R3 utilities and explicit extensions."""
import ast,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'experiments/r3_graph_residual_gpu/kernel.py'
base=SOURCE.read_text(encoding='utf-8')

def section(start,end):
    assert base.count(start)==1 and base.count(end)==1,(start,end)
    return base[base.index(start):base.index(end)]

configs=[dict(folder='r4_isomer_motifs_gpu',experiment='R4-ISOMER-MOTIFS',arms=('full','differential','shuffled'),
    seeds=(8401,8402),title='CASMI26 R4 Isomer Motifs GPU',slug='casmi26-r4-isomer-motifs-gpu',
    pairs=[('differential','full'),('differential','shuffled'),('shuffled','full'),('differential','r1'),('full','r1')],
    primary='differential_minus_full',subset='hard',max_seconds=10800),
    dict(folder='r5_joint_views_gpu',experiment='R5-JOINT-VIEWS',arms=('late','joint','joint_no_energy'),
    seeds=(8501,8502),title='CASMI26 R5 Joint Views GPU',slug='casmi26-r5-joint-views-gpu',
    pairs=[('joint','late'),('joint_no_energy','late'),('joint','joint_no_energy'),('joint','r1'),('late','r1')],
    primary='joint_minus_late',subset='all',max_seconds=10800)]
for c in configs:
    folder=ROOT/'experiments'/c['folder'];runtime=(HERE/'common_runtime.py').read_text()
    prefix=base[:base.index('class Model(nn.Module):')]
    prefix=prefix.replace("ARMS=('fingerprint','graph','hybrid');SEEDS=(8301,8302);DIM=256;BATCH=32",
        f"ARMS={c['arms']!r};SEEDS={c['seeds']!r};DIM=256;BATCH=32\nMAX_SECONDS={c['max_seconds']}\nEXPERIMENT={c['experiment']!r}")
    prefix=prefix.replace('class Data:', 'class BaseData:')
    prefix=prefix.replace('"""R3: molecular connectivity as a residual to frozen physical evidence, Kaggle GPU."""',
        '"""'+(folder/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""')
    model=section('class Model(nn.Module):','@torch.inference_mode()').replace('class Model(nn.Module):','class BaseModel(nn.Module):')
    prediction=section('@torch.inference_mode()','def preflight(data):') if c['folder'].startswith('r5') else ''
    fit=section('def fit(data,arm,seed,epochs):','def interval(delta,rows):')
    fit=fit.replace('>13680','>MAX_SECONDS-300').replace('float(F.softplus(model.log_physical_weight))','float(F.softplus(model.log_physical_weight).detach())')
    evaluation=section('def interval(delta,rows):','def main():')
    evaluation=evaluation.replace("[('hybrid','fingerprint'),('graph','fingerprint'),('hybrid','r1'),('graph','r1'),('fingerprint','r1')]",repr(c['pairs']))
    begin=evaluation.index("    primary=panels['evaluation/all']")
    end=evaluation.index('    np.savez_compressed',begin)
    candidate=c['arms'][1];control=c['arms'][0]
    gate=f'''    primary=panels['evaluation/{c['subset']}']['comparisons'][{c['primary']!r}]
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,both_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
        all_nonnegative=panels['evaluation/all']['comparisons'][{c['primary']!r}]['delta_mrr25']>=0,
        hard_nonnegative=panels['evaluation/hard']['comparisons'][{c['primary']!r}]['delta_mrr25']>=0,
        beats_r1=panels['evaluation/all']['comparisons']['{candidate}_minus_r1']['delta_mrr25']>0)
'''
    if c['folder'].startswith('r4'):
        gate+="    gate['beats_shuffled_mask']=panels['evaluation/hard']['comparisons']['differential_minus_shuffled']['delta_mrr25']>0\n"
    gate+="    gate['passed']=all(gate.values())\n"
    evaluation=evaluation[:begin]+gate+evaluation[end:]
    evaluation=evaluation.replace("experiment='R3-GRAPH-RESIDUAL'","experiment=EXPERIMENT")
    evaluation=evaluation.replace('oracle_formula=True,not_leaderboard_estimate=True,','oracle_formula=True,shared_r3_benchmark=True,independent_replication=False,not_leaderboard_estimate=True,')
    source=prefix+model+prediction+'\n'+(folder/'extension.py').read_text()+'\n'+runtime+'\n'+fit+evaluation+base[base.index("if __name__=='__main__':"):]
    ast.parse(source)
    (folder/'kernel.py').write_text(source,encoding='utf-8')
    metadata=dict(id='jarturo/'+c['slug'],title=c['title'],code_file='kernel.py',language='python',kernel_type='script',
        is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
        dataset_sources=['jarturo/casmi26-r3-graph-residual-inputs'],competition_sources=[],kernel_sources=[],model_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE,HERE/'common_runtime.py',Path(__file__),folder/'extension.py',folder/'PROTOCOL.txt',folder/'kernel.py']}
    (folder/'build_manifest.json').write_text(json.dumps(dict(config=c,files=hashes),indent=2),encoding='utf-8')
    print(c['experiment'],len(source),'bytes',hashes[str((folder/'kernel.py').relative_to(ROOT))])

