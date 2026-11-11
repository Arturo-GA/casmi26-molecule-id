"""Replicate the frozen policy, with explicit and bounded panel-only substitutions."""
import json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent;S=H.parent/'r44_multiview_information'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((S/'COMPLETED_REVIEW.json').read_text())['scientific_status']=='REAL_MULTIVIEW_DEVELOPMENT_SIGNAL'
manifest={}
for name in ('r44_common.py','prepare.py','infer.py','evaluate.py','audit.py'):
    source=S/name;dest=H/name;assert not dest.exists();text=source.read_text(encoding='utf8');changes=[]
    def replace(old,new):
        global text
        assert text.count(old)==1,(name,old,text.count(old));text=text.replace(old,new);changes.append(dict(before=old,after=new))
    if name=='r44_common.py':replace("experiment='R44'","experiment='R45'")
    if name=='prepare.py':
        replace("selection_part.to_numpy()==0);assert len(qs)==2095","selection_part.to_numpy()==1);assert len(qs)==2001")
        replace("R36 calibration A only","R36 preexisting B only")
    if name=='evaluate.py':
        replace("ref=read(ROOT/'experiments/r43_fingerprint_readout/selection.json')['reports_A']['loglikelihood_mass']['metrics']", "ref=read(ROOT/'experiments/r43_fingerprint_readout/INTERNAL_RESULTS.json')['reference_B']")
        replace("status='REAL_MULTIVIEW_DEVELOPMENT_SIGNAL' if real else 'ORACLE_OPPORTUNITY_ONLY' if opportunity else 'MULTIVIEW_OPPORTUNITY_NOT_ESTABLISHED'", "status='MULTIVIEW_REPLICATED_ON_B' if real else 'LOCKED_MULTIVIEW_NOT_REPLICATED'")
        replace("observed_A_only=True", "preexisting_B=True,independent_confirmation=False")
        replace("next_action='TEST_LOCKED_MEAN_POLICY_ON_B' if real else 'TRAIN_ONE_PAIRED_MULTIVIEW_PILOT' if opportunity else 'CHANGE_HYPOTHESIS_NO_LARGE_CACHE'", "next_action='PREPARE_MATCHED_MULTIVIEW_LEARNER_AND_0480_COMPARISON' if real else 'CHANGE_HYPOTHESIS_NO_ADOPTION'")
    if name=='audit.py':
        replace("'R44 completo y auditado: '","'R45 completo y auditado: '")
        replace("'Panel: calibracionA2095 previamente observado; no confirmacion independiente.'", "'Panel:B2001 preexistente, politica elegida enA; no reserva de confirmacion independiente.'")
    compile(text,str(dest),'exec');dest.write_text(text,encoding='utf8');manifest[name]=dict(source_sha256=sha(source),destination_sha256=sha(dest),changes=changes)
(H/'CLONED_POLICY.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print('Cloned frozen policy with panel-only substitutions')
