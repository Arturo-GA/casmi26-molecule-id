from common import *
from datetime import datetime,timezone
assert read(HERE/'dossier_manifest.json')['status']=='PASS';assert not (HERE/'support_freeze.json').exists()
files=[HERE/p for p in ('PROTOCOL.txt','technical_config.json','dossier_manifest.json','automatic_rankings.json','retrieval.json','exact_scores.json','preparation_audit.json','runtime_derivation.json','score_alignment_audit.json')]
files+=list(HERE.glob('*.py'))
for arm in ('original','expanded'):
    files.extend(HERE/arm/p for p in ('frozen_scores.npz','inference_audit.json','r10_features/arrays.npz','r10_features/physical.npz','r10_features/physical_audit.json'))
save(HERE/'support_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),labels_opened=False,hashes={str(p.relative_to(HERE)):sha(p) for p in files}))
save(HERE/'state.json',dict(status='RUNNING_INDIVIDUAL_REVIEW',reviewed=0,target=200,answers_opened=False,training=False,gpu_assistance_finished=True,eta_initial='2–4h',utc=datetime.now(timezone.utc).isoformat()))
print('Support files frozen; begin manual case review. Answer file remains sealed.')
