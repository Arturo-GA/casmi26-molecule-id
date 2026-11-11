"""Close the experiment only after scientific and report audits pass."""
from common import *
from datetime import datetime,timezone
assert read(HERE/'audit.json')['status']=='PASS'
assert read(HERE/'report_qa.json')['status']=='PASS'
f=read(HERE/'final_freeze.json')
for rel,digest in f['hashes'].items():assert sha(HERE/rel)==digest,rel
assert sha(HERE/'REPORT.html')==read(HERE/'report_build.json')['report_sha256']
assert read(HERE/'report_qa.json')['manual_rationale_fields_checked']==800
now=datetime.now(timezone.utc).isoformat();e=read(HERE/'evaluation.json')
paths=['PROTOCOL.txt','final_freeze.json','predictions_frozen.json','unblind_event.json','evaluation.json','audit.json','audit.py','diagnosis.json','diagnose.py',
    'RESULTS.txt','REPORT.html','build_report.py','report_build.json','report_qa.json','qa_report.mjs','public_rows_post_unblind.json','complete.py',
    'report_desktop.png','report_case_desktop.png','report_mobile.png','report_case_mobile.png']
save(HERE/'completion_manifest.json',dict(status='COMPLETE_AUDITED_INDIVIDUAL',utc=now,hashes={p:sha(HERE/p) for p in paths},
    visual_inspection='Desktop summary, desktop molecular case and320px mobile error case inspected; diagrams render, no overflow.',
    prior_predictions_and_rationales_unchanged=True,followup_experiments_started=False,training_started=False,publicly_published=False))
state=read(HERE/'state.json');state.update(status='COMPLETE_AUDITED_INDIVIDUAL',updated_utc=now,reviewed=200,answers_opened=True,
    result_top1=170,result_manual_top3=184,primary_baseline_top1=137,primary_corrected=36,primary_damaged=3,
    scientific_audit='PASS',report_qa='PASS',gpu_assistance_finished=True,followup_experiments_started=False)
save(HERE/'state.json',state)
status=ROOT/'experiments/STATUS.txt'
entry=(f'\n\n{now} R20 INDIVIDUAL BLIND200 COMPLETE_AUDITED: explicitly requested individual assistant review of200new identities/481spectra;140common+60P/B/Si/Se/I,193strictformula/scaffold+7preregisteredB/Siidentity-onlydiagnostics. '
       '20batches of10 individually authored beforefinalfreeze23:53:35UTC;answersfirstopened23:57:51UTC. '
       'IndividualTop1 170/200(85%),manualprefixTop3 184/200;MRR25 .888381 MIXED withautomatic tail. '
       'R13primary137/.774727,otherseeds146and139,consensus145/.800800,coverageoriginal145/.799665,expanded134/.765315. '
       '50primarychoiceschanged:36corrected,3damaged,11bothwrong;net+33,pairedTop1CI[+.110,+.220],scaffoldCI[+.110,+.22335],MRRdelta+.113654CI[+.074069,+.154654]. '
       '31correctionsalreadyinoriginalpool,5rescued. Common115/140vs93;rare55/60vs44;P34/35,I17/17,B2/4,Si1/3,Se1/1;strict167/193,diagnostic3/7. '
       'Recovery187->194;6missing+24rankingerrors,19rankingerrorssameformula. Waterchoices1/5correct. Confidencehigh106/109,medium41/46,low23/45;all45abstentionscounted. '
       'Enveda80only60->62;GNPS63->88/97. Publicmetadata/precursordiscrepanciesonmissingcasesretainedasfailures. '
       '287frozenfiles,2400rankings,2800case-metrics,481rawrow10fieldchecks,32exclusionpins,29044candidatekeysPASS;800manualrationalefieldsreportpreserved. '
       'REPORT.html200cases586diagramsdesktop/mobile320pxQAPASS;31MBoffline. '
       'LocalGPUfrozenassistance163.891s,CPU1core,notraining/newKaggle/submission/NISTexternal/GitHub/automation/sitepublication. '
       'Proceduralblinding/knowncatalogue,notMIDX0.479/notLB/medalestimate. NextsignalautomationonnewholdoutPROPOSALONLY. SeeR20/RESULTS.txt.\n')
assert 'R20 INDIVIDUAL BLIND200 COMPLETE_AUDITED' not in status.read_text(encoding='utf-8')
with status.open('a',encoding='utf-8') as handle:handle.write(entry)
print(json.dumps(state,ensure_ascii=False,indent=2))
