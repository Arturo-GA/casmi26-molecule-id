"""Exhaustive R59 raw-SMILES feature/identity contract audit; no answer access."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from rdkit import Chem,RDLogger,rdBase
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

def main():
    assert not (HERE/'R59_INPUT_AUDIT.json').exists()
    verify();disk();assert rdBase.rdkitVersion=='2026.03.3';started=time.monotonic()
    panels=read(R59/'inputs/panels.json');strings=read(R59/'inputs/structure_smiles.json')
    keys={};base=set()
    for p in panels:
        for i,v in enumerate(p['candidates']):
            keys.setdefault(v['smiles'],set()).add(v['key'])
            if i<25:base.add(v['smiles'])
    old_strings=read(R48/'inputs/public_candidate_smiles.json');old_lookup={s:i for i,s in enumerate(old_strings)}
    old_fp=np.load(R48/'inputs/public_candidate_fps.npy',mmap_mode='r',allow_pickle=False)
    cache=IdentityCache();mismatches=[];fp_bad=[];base_bad=[];reused=0;sample_checks=0
    for i,s in enumerate(strings):
        key,canonical,formula,mass,packed=cache.get(s)
        mismatch=keys[s]!={key}
        if mismatch:
            m=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(m);normal=Chem.MolToSmiles(m)
            normal_key=metric_key(normal)
            mismatches.append(dict(index=i,smiles=s,stored_keys=sorted(keys[s]),raw_metric_key=key,normalized_smiles=normal,
                normalized_metric_key=normal_key,public_canonical_smiles=canonical,formula=formula,
                original_base_candidate=s in base,raw_metric_key_independent=metric_key(s)))
            assert mismatches[-1]['raw_metric_key_independent']==key
            if s in base:base_bad.append(s)
        if s in old_lookup:
            reused+=1
            if not np.array_equal(np.frombuffer(packed,np.uint8),old_fp[old_lookup[s]]):fp_bad.append(s)
        if i%251==0:
            assert metric_key(s)==key;sample_checks+=1
        if i%500==0 or i+1==len(strings):
            cache.commit();elapsed=time.monotonic()-started;disk()
            state('AUDITING_ALL_R59_IDENTITIES',active_process=True,structures_done=i+1,structures_total=len(strings),
                mismatches=len(mismatches),base_mismatches=len(base_bad),public_feature_mismatches=len(fp_bad),
                elapsed_seconds=elapsed,estimated_remaining_seconds=elapsed/(i+1)*(len(strings)-i-1))
            save(HERE/'KEY_MISMATCHES_PARTIAL.json',mismatches)
            print('IDENTITIES',i+1,'/',len(strings),'mismatch',len(mismatches),'base',len(base_bad),'seconds',round(elapsed),flush=True)
    cache.close()
    save(HERE/'KEY_MISMATCHES.json',mismatches)
    report=dict(status='ALL_R59_STRINGS_AUDITED',utc=utc(),seconds=time.monotonic()-started,
        unique_structures=len(strings),stored_key_mismatches=len(mismatches),baseline_identity_mismatches=len(base_bad),
        cached_public_features_checked=reused,cached_public_feature_mismatches=len(fp_bad),feature_mismatch_smiles=fp_bad,
        independent_metric_checks=sample_checks+len(mismatches),rdkit=rdBase.rdkitVersion,
        mismatch_file_sha256=sha(HERE/'KEY_MISMATCHES.json'),labels_read=False,sealed_reserves_opened=False)
    save(HERE/'R59_INPUT_AUDIT.json',report);print(json.dumps(report),flush=True)
    assert not base_bad and not fp_bad,'Baseline identity/features changed: stop before continuation'

if __name__=='__main__':main()
