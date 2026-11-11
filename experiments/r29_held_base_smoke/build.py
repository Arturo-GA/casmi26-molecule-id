"""Derive reviewed adapter with exact checkpoint substitutions; never launches."""
import sys,ast,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
R23=HERE.parent/'r23_teacher_student_enveda';UP=HERE/'upload'
BEST='969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'
FOLD1='1739d5683fa94fd73fe3b37db98ac364cb5dfdc22ad5bea9789be9c48d7cadc4'

def replace_once(text,old,new,count=1):
    assert text.count(old)==count,(old[:100],text.count(old));return text.replace(old,new)

def main():
    assert not (HERE/'push_intent.json').exists()
    prep=read(HERE/'preparation.json')
    for name,digest in prep['files'].items():assert sha(UP/name)==digest,name
    mask=(R23/'mask_references.py').read_text(encoding='utf-8').replace('R23','R29').replace('r23_','r29_')
    mask=replace_once(mask,"assert len(_blocked)==spec['n_queries']==100","assert spec['n_queries']==12 and len(_blocked)>=12")
    mask=replace_once(mask,'assert seen==100 and mask.sum()>=100','assert seen>=12 and mask.sum()>=12')
    mask=replace_once(mask,'assert seen==100','assert seen>=12')
    (UP/'mask_references.py').write_text(mask,encoding='utf-8')
    adapter=(R23/'upload/public_adapter.py').read_text(encoding='utf-8').replace('R23','R29').replace('r23_','r29_')
    adapter=replace_once(adapter,"a['identities_removed']==100","a['identities_removed']>=12")
    adapter=replace_once(adapter,"        if i==32:","""        if i==26:
            old=\"fpnet_fold0.pt\";new=\"fpnet_fold1.pt\"
            assert code.count(old)==1
            code=code.replace(old,new)
            oldsha=\"ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0\"
            assert code.count(oldsha)==1
            code=code.replace(oldsha,\"1739d5683fa94fd73fe3b37db98ac364cb5dfdc22ad5bea9789be9c48d7cadc4\")
        if i==32:""")
    adapter=replace_once(adapter,"        print('R10 PUBLIC CELL',i,'START',flush=True)","""        if i==11:
            old=\"BUNDLE, 'final_model.pt'\"
            assert s.count(old)==2
            s=s.replace(old,\"BUNDLE, 'best_validation_model.pt'\")
            adaptations.append(dict(cell=i,change='Sanpier retained validation checkpoint, both calls'))
        print('R10 PUBLIC CELL',i,'START',flush=True)""")
    adapter=replace_once(adapter,"            prior=scope['MODULES']['runner.py'];modified=patched_runner(prior)","""            assert scope['MODEL_PINS'].pop('final_model.pt')=='44436b2daec64373e66f9120dd2389c24fc83dd9430ebeeac18e3cb49dcb9642'
            scope['MODEL_PINS']['best_validation_model.pt']='969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'
            prior=scope['MODULES']['runner.py'];modified=patched_runner(prior)""")
    adapter=replace_once(adapter,"public final neural explicitly refit on these identities; paired incremental teacher test only",'Sanpier validation checkpoint and PubChem fold1 retained; full1 exposed; A+B/LightGBM exact identity exposure unknown; partial validation only')
    adapter=replace_once(adapter,"    integrity['faults']=faults",f"    integrity['held_checkpoints']={{'best_validation_model.pt':'{BEST}','fpnet_fold1.pt':'{FOLD1}'}}\n    integrity['faults']=faults")
    (UP/'public_adapter.py').write_text(adapter,encoding='utf-8')
    # Student chemistry imports the untouched graph implementation and original R27 helpers.
    chemistry=(UP/'student_chemistry.py').read_text(encoding='utf-8')
    chemistry=replace_once(chemistry,'from common import *','from runtime_common import *')
    (UP/'chemistry_runtime.py').write_text(chemistry,encoding='utf-8')
    # Graph code imports constants from common. Exact R27 constants/hash rule are required.
    runtime=(UP/'student_common.py').read_text(encoding='utf-8').replace('ROOT=HERE.parents[1]','ROOT=HERE.parent')
    (UP/'common.py').write_text(runtime,encoding='utf-8');(UP/'runtime_common.py').write_text(runtime,encoding='utf-8')
    for name in ['preflight.py','score_student.py','fusion.py','PROTOCOL.txt']:shutil.copyfile(HERE/name,UP/name)
    checks=(R23/'check_contracts.py').read_text(encoding='utf-8').replace('R23','R29')
    (UP/'check_contracts.py').write_text(checks,encoding='utf-8')
    pins={'features.py':'a97ad9b3ab3711517864d56e497e1672cb29bb05683c72b52db9f9b0a17b1455',
        'model.py':'2547418857386d1c2513fd1ab6c70961e6a96e73d9d495bbfe3052197e69dc39',
        'config.json':'563fb2a2a81ca48ea094f9ab78c157a48a6e9a5503e85e6ce8f0fb3615c1cc03','best_validation_model.pt':BEST}
    save(UP/'checkpoint_pins.json',dict(sanpier=pins,fold1=FOLD1,fold1_inputs_sha256='b8fbabb0bcd9ff5a49c55b4f6d29b1bae9d1df0fde2742bb933e574e3817dfd1'))
    for p in UP.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    manifest=dict(experiment='R29-HELD-BASE-SMOKE',queries=12,spectra=36,private=True,answer_keys_in_payload=False,competition_submission=False,
        files={p.name:sha(p) for p in UP.iterdir() if p.is_file() and p.name not in ['launch_manifest.json','dataset-metadata.json']})
    save(UP/'launch_manifest.json',manifest);save(UP/'dataset-metadata.json',dict(id='jarturo/casmi26-r29-heldbase-smoke-inputs',title='CASMI26 R29 Held Base Smoke Inputs',licenses=[dict(name='other')]))
    launch=HERE/'launch';launch.mkdir(exist_ok=True)
    meta=read(R23/'launch/kernel-metadata.json');meta.update(id='jarturo/casmi26-r29-heldbase-r28-smoke-gpu',title='CASMI26 R29 Held Base R28 Smoke GPU')
    meta['dataset_sources']=[s for s in meta['dataset_sources'] if not s.startswith('jarturo/')]+['jarturo/casmi26-r29-heldbase-smoke-inputs']
    save(launch/'kernel-metadata.json',meta)
    text=(HERE/'kernel_template.py').read_text(encoding='utf-8').replace('__MANIFEST_SHA__',sha(UP/'launch_manifest.json'));ast.parse(text);(launch/'kernel.py').write_text(text,encoding='utf-8')
    report=dict(status='BUILT_NOT_LAUNCHED',utc=utc(),files=len(manifest['files']),bytes=sum(p.stat().st_size for p in UP.iterdir() if p.is_file()),
        manifest_sha256=sha(UP/'launch_manifest.json'),kernel_sha256=sha(launch/'kernel.py'),held_checkpoints=pins)
    save(HERE/'build_manifest.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
