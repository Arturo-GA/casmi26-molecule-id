"""Synthetic evaluator checks only; never opens real panel answers or predictions."""
import importlib.util, json, uuid
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('curator',HERE/'curator_evaluate.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
pd=e.pd

def save_jsonl(path,rows):path.write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf-8')
def expect_reject(fn,message):
    try:fn()
    except ValueError:return
    raise AssertionError('Did not reject '+message)

def checks():
    # Explicit toy identities; no scientific labels and no R67/R68 panel access.
    truth='CCO';recovered='CC#N';parent='CO'
    truthkey=e.key(truth);reckey=e.key(recovered)
    ids={f'toy_{i:02}' for i in range(20)}
    class Guard:
        def blocked(self,s):return e.key(s)==truthkey
    rows=[];traces=[]
    for q in sorted(ids):
        rec=[dict(smiles=recovered,key=reckey,pid=1)]
        gen=[dict(smiles=truth,key=truthkey,pid=-1,parent_sid=7,parent_smiles=parent,combo=['toy'],raw=truth)]
        ga=dict(query_id=q,mode=e.ARMS[0],audit_complete=True,observer_errors=[],generation_exception=None,
            parents=[dict(sid=7,parent_smiles=parent)],products=[dict(status='accepted',raw=truth,standardized=truth,
                parent_sid=7,parent_smiles=parent,combo=['toy'],origin='original_path')])
        traces.append(dict(query_id=q,arm=e.ARMS[0],target_mass=46.,recovered_candidates=rec,generated_proposals=gen,generation_audit=ga))
        exported=[dict(gen[0],metric_key=truthkey,rank_by_stage={'submission.csv':1},known_documentation_prior_entry=True)]
        rows.append(dict(query_id=q,arm=e.ARMS[0],recovered_candidates=rec,generated_proposals=exported,generation_audit=ga,
                         final_top25=[dict(smiles=truth,key=truthkey,rank=1,generated_in_engine1=True),
                                      dict(smiles=recovered,key=reckey,rank=2,generated_in_engine1=False)]))
    parentdir=HERE/'curator_checks';parentdir.mkdir(exist_ok=True)
    # Persist tiny synthetic fixtures for review. TemporaryDirectory's mode0700
    # is incompatible with this Windows sandbox's inherited workspace ACLs.
    with nullcontext(parentdir/('synthetic_'+uuid.uuid4().hex[:8])) as temp:
        folder=Path(temp)
        folder.mkdir()
        pd.DataFrame({'molecule_id':sorted(ids),'smiles':[truth+';'+recovered]*20}).to_csv(folder/'submission.csv',index=False)
        pd.DataFrame({'molecule_id':[],'smiles':[],'source':[]}).to_parquet(folder/'outsider_evidence.parquet',index=False)
        (folder/'eng_lists.json').write_text(json.dumps({q:{'smiles':[recovered],'keys':[reckey]} for q in ids}),encoding='utf-8')
        save_jsonl(folder/'r68_engine1_trace.jsonl',traces)
        save_jsonl(folder/'r68_predictions.jsonl',rows)
        args=(folder,{'files':{'submission.csv':'synthetic'}},e.ARMS[0],ids,Guard())
        indexed,audit=e.audit_predictions(*args)
        assert len(indexed)==20 and audit['generated_lineages_checked']==20
        mutations=[
            ('final order mismatch',lambda r:r[0]['final_top25'].reverse()),
            ('false generated flag',lambda r:r[0]['final_top25'][0].update(generated_in_engine1=False)),
            ('wrong stage rank',lambda r:r[0]['generated_proposals'][0]['rank_by_stage'].update({'submission.csv':2})),
            ('duplicate final identity',lambda r:r[0]['final_top25'][1].update(smiles=truth,key=truthkey,generated_in_engine1=True)),
            ('altered accepted lineage',lambda r:r[0]['generated_proposals'][0].update(parent_sid=8)),
        ]
        for name,mutate in mutations:
            bad=deepcopy(rows);mutate(bad);save_jsonl(folder/'r68_predictions.jsonl',bad)
            expect_reject(lambda:e.audit_predictions(*args),name)
        bad=deepcopy(traces);bad[0]['recovered_candidates'][0].update(smiles=truth,key=truthkey)
        badrows=deepcopy(rows);badrows[0]['recovered_candidates']=bad[0]['recovered_candidates']
        save_jsonl(folder/'r68_engine1_trace.jsonl',bad);save_jsonl(folder/'r68_predictions.jsonl',badrows)
        expect_reject(lambda:e.audit_predictions(*args),'masked recovered candidate')
    answers={'cases':[dict(case_id=q,key=truthkey,smiles=truth,structure_withdrawn=i<12) for i,q in enumerate(sorted(ids))]}
    base={q:dict(v) for q,v in indexed.items()}
    for v in base.values():v['recovered']=set()
    paired={e.ARMS[0]:deepcopy(base),e.ARMS[1]:deepcopy(base)}
    assert e.evaluate(paired,answers)[3]['passed'] is False  # Identical results cannot pass.
    first=sorted(ids)[0]
    paired[e.ARMS[0]][first]['rank25']=['toy_other_1','toy_other_2',reckey,truthkey]
    assert e.evaluate(paired,answers)[3]['passed'] is True
    control=sorted(ids)[12]
    paired[e.ARMS[1]][control]['rank25']=[reckey,truthkey]
    gate=e.evaluate(paired,answers)[3]
    assert gate['overall_mean_rr_strictly_positive'] is True and gate['passed'] is False
    print(json.dumps({'status':'PASS_SYNTHETIC_ONLY','real_panel_labels_opened':False,'real_predictions_opened':False,
                      'prediction_mutation_rejections':len(mutations)+1,'scientific_gate_cases':3}))

if __name__=='__main__':checks()
