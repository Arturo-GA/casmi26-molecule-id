"""Record finished R19 only after numerical and report QA pass."""
from common import *
from datetime import datetime,timezone
assert not (HERE/'state.json').exists(),'Already finalized'
for file in ('audit.json','report_qa.json','mechanism_tests.json'):assert read(HERE/file)['status']=='PASS'
f=read(HERE/'freeze.json')
for rel,digest in f['hashes'].items():assert sha(HERE/rel)==digest,rel
assert read(HERE/'report_build.json')['report_sha256']==sha(HERE/'REPORT.html')
e=read(HERE/'evaluation.json');assert e['n']==200 and not e['comparisons']['combined_neural']['exploratory_gate_pass'] and not e['comparisons']['signal_same_pool']['exploratory_gate_pass']
now=datetime.now(timezone.utc).isoformat()
state=dict(status='COMPLETE_AUDITED_NOT_ADOPTED',utc=now,experiment='R19',development_n=100,confirmation_n=200,large_shuffle_population=137109,training_started=False,kaggle_notebooks_launched=0,submissions=0,local_gpu_inference_complete=True,report='REPORT.html',
    selected_retrieval='R4',alpha=.1,rrf_weight=.2,main_result='Recovery190->195/200, coverage129->121top1, R13principal137->116top1; exact-composition signal2corrections/2damages, no confirmed net gain. Preserve original comparator.',
    remaining_work_for_this_request=[],next_step='Proposals only in NEXT_STEPS.txt: conditional retrieval, view consistency, ion hypotheses and supervised hard-negative ranking; fresh confirmation needed.',no_automatic_continuation=True)
save(HERE/'state.json',state)
files=[p for p in HERE.iterdir() if p.suffix in ('.py','.mjs','.txt','.html','.json') and p.name not in ('retrieval.json','exact_scores.json','final_artifacts.json')]
manifest=dict(status='PASS',utc=now,files={str(p.relative_to(HERE)):sha(p) for p in sorted(files)},frozen_inputs_and_predictions_manifest='freeze.json',note='All source/input/score artifacts remain local; no public upload. Report and screenshots passed desktop/mobile QA.')
save(HERE/'final_artifacts.json',manifest)
entry=f'\n\n{now} R19 MIXED BLIND200 COMPLETE_AUDITED_NOT_ADOPTED: shuffle137109eligible,300newqueries809spectra=100dev+200confirmation; identity/formula/scaffold-disjoint between splits,200distinctconfirmation scaffolds,140common60P/I/B/Si/Se,43historicallystrict. R4unionviews25ppm+H2O chosen ONLYdev; testrecovery190->195,meanpool69.36->140.485. Coverage129->121top1,MRR.739287->.708011; exactalpha.1=121top1/MRR.708794,2gains2damagesCIincludes0. R13seed8601original137top1/.766167->expanded116/.684930->chemicalfusion116/.695792; all3seedsworsevsoriginal. RareR13original36/60->combined19/60. 8of11physicalretrievaldamagesfromH2Ocandidates;3of5recoveriesfromindividualviews,1widerwindow,1H2O. Keeporiginalbaseline; proposalsONLYconditionalretrievalandhardnegatives,notraining. Frozenpredictionsbeforeunblind,47artifact/19802key/7200ranking/4800metric/809rawrowchecksPASS;48encoderexact,16384CPU/GPU. Pipeline176.266s,6GiBcap/peak.554GiB,CPU1core. REPORT.html200cases277structuresdesktop/mobileQA PASS. No newKaggle/submissions/NISTexternal/GitHub/automation/sitepublication;R10resultsuntouched. NotMIDX0.479/notLB/medalestimate. SeeR19/RESULTS.txt,state.json,NEXT_STEPS.txt.\n'
with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as fh:fh.write(entry)
print(json.dumps(state,ensure_ascii=False,indent=2));print('Final artifact hashes',len(manifest['files']))
