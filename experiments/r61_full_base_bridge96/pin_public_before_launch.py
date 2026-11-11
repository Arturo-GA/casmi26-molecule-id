"""Remove the upstream wrapper's permissive model fallback before any engine runs."""
from pathlib import Path
import json,hashlib,shutil
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not(HERE/'push_intent.json').exists()
    old=read(HERE/'BUILD.json');assert old['status']=='PREPARED_NOT_LAUNCHED'
    backup=HERE/'before_public_pin_guard';backup.mkdir(exist_ok=False)
    for p in [HERE/'BUILD.json',HERE/'upload/public_adapter.py',HERE/'upload/launch_manifest.json',HERE/'launch/kernel.py']:
        shutil.copyfile(p,backup/p.name)
    p=HERE/'upload/public_adapter.py';s=p.read_text(encoding='utf-8')
    needle="        print('R61 OUTER CELL',i,'DONE',flush=True)"
    insert="""        if i==12:
            original_materialise=scope['materialise_sources']
            def checked_materialise():
                bundle=original_materialise()
                for name,digest in scope['MODEL_PINS'].items():
                    assert sha(Path(bundle)/name)==digest, 'Public bundle mismatch:'+name
                scope['R61_PUBLIC_PIN_CHECKED']=True
                return bundle
            scope['materialise_sources']=checked_materialise
        print('R61 OUTER CELL',i,'DONE',flush=True)"""
    assert s.count(needle)==1;s=s.replace(needle,insert)
    needle="    assert sha(root/'ours_bundle/final_model.pt')==SECOND_SHA"
    assert s.count(needle)==1;s=s.replace(needle,"    assert scope['R61_PUBLIC_PIN_CHECKED']\n"+needle)
    needle='        two_scorers_applied=True,second_scorer_sha256=SECOND_SHA,'
    assert s.count(needle)==1;s=s.replace(needle,'        public_model_pins_verified=True,two_scorers_applied=True,second_scorer_sha256=SECOND_SHA,')
    compile(s,str(p),'exec');p.write_text(s,encoding='utf-8')
    mp=HERE/'upload/launch_manifest.json';m=read(mp);m['files']['public_adapter.py']=sha(p)
    m.update(artifact_version=2,public_bundle_fail_fast=True)
    mp.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    kp=HERE/'launch/kernel.py';k=kp.read_text(encoding='utf-8');assert k.count(old['manifest_sha256'])==1
    k=k.replace(old['manifest_sha256'],sha(mp));compile(k,str(kp),'exec');kp.write_text(k,encoding='utf-8')
    old.update(utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(mp),kernel_sha256=sha(kp),
        public_bundle_fail_fast=True,input_dataset_version=2,previous_build_sha256=sha(backup/'BUILD.json'))
    (HERE/'BUILD.json').write_text(json.dumps(old,indent=2)+'\n',encoding='utf-8')
    print('Both public checkpoints now checked before full engines; no prior job launched')
if __name__=='__main__':main()
