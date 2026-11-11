"""Family-specific exact identification and family detection, on frozen held-out outputs."""
import collections,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R13=HERE.parent/'r13_molecular_families_local_gpu'
def main():
    rows=json.loads((HERE/'molecular_results.json').read_text());ann=json.loads((HERE/'reference_annotations.json').read_text())
    vocab=json.loads((R13/'input_external/vocabulary.json').read_text());field='NPC_SUPERCLASSES'
    columns={s.split('::',1)[1]:i for i,s in enumerate(vocab['labels']) if s.startswith(field+'::')}
    names=sorted(set(columns)|{name for r in rows for name in ann.get(r['key'],{}).get(field,[])})
    with np.load(HERE/'family_probabilities.npz') as z:prob=z['probabilities']
    assert prob.shape[:2]==(3,len(rows))
    family_columns=np.array(list(columns.values()))
    family_top1=family_columns[np.argmax(prob[:,:,family_columns],axis=2)]
    family_top3=family_columns[np.argsort(-prob[:,:,family_columns],axis=2)[:,:,:3]]
    all_ranks=np.array([r['ranks'] for r in rows]);families=[];covered=set()
    for name in names:
        ids=[i for i,r in enumerate(rows) if name in ann.get(r['key'],{}).get(field,[])];covered.update(ids);n=len(ids)
        r=all_ranks[ids] if n else np.empty((0,3));correct=r==1;short=(r>1)&(r<=25);lost=r>25
        column=columns.get(name);train=None if column is None else vocab['support_in_family_train'][column]
        family_recall=(prob[:,ids,column]>=.5).mean(1).tolist() if n and column is not None else None
        mistakes=[];same_formula=0;known_predictions=0;same_family=0;confusions=collections.Counter();examples=[]
        for i in ids:
            query=rows[i]
            for s,pred in enumerate(query['predictions']):
                if query['ranks'][s]==1:continue
                mistakes.append((i,s));same_formula+=pred['formula']==query['formula']
                labels=ann.get(pred['key'],{}).get(field,[])
                if labels:
                    known_predictions+=1;same_family+=name in labels
                    confusions.update(label for label in labels if label!=name)
            # Stable errors and compact molecules are useful concrete examples, not prevalence estimates.
            if query['ranks'][0]>1:
                priority=(len(set(p['key'] for p in query['predictions']))==1,query['predictions'][0]['formula']==query['formula'],-len(query['smiles']))
                examples.append((priority,i))
        example=None
        if examples:
            i=max(examples)[1];example=dict(kind='error',true=rows[i]['smiles'],predicted=rows[i]['predictions'][0]['smiles'],
                 true_formula=rows[i]['formula'],predicted_formula=rows[i]['predictions'][0]['formula'],key=rows[i]['key'],rank=rows[i]['ranks'][0])
        elif n:
            i=min(ids,key=lambda i:len(rows[i]['smiles']));example=dict(kind='correct',true=rows[i]['smiles'],true_formula=rows[i]['formula'],key=rows[i]['key'])
        rates=correct.mean(0).tolist() if n else None;accuracy=float(correct.mean()) if n else None
        if n==0:status='sin_pruebas'
        elif n<15:status='muy_pocos'
        elif n<30:status='pocos'
        elif accuracy<.5:status='dificil'
        elif accuracy<.8:status='mejorar'
        else:status='bien'
        result=dict(name=name,n=n,accuracy=accuracy,correct_per_run=correct.sum(0).astype(int).tolist(),accuracy_per_run=rates,
            shortlisted_wrong=float(short.mean()) if n else None,below25=float(lost.mean()) if n else None,
            family_recall=float(np.mean(family_recall)) if family_recall is not None else None,family_recall_per_run=family_recall,
            family_top1=float((family_top1[:,ids]==column).mean()) if n and column is not None else None,
            family_top3=float((family_top3[:,ids]==column).any(2).mean()) if n and column is not None else None,
            explicit_family_output=column is not None,training_label_examples=train,status=status,
            errors_total_runs=len(mistakes),errors_same_formula=same_formula,prediction_family_known=known_predictions,
            errors_same_family=same_family,confusions=confusions.most_common(3),example=example,
            sources=dict(collections.Counter(rows[i]['source'] for i in ids)),
            members=[rows[i]['key'] for i in ids],median_candidates=float(np.median([rows[i]['candidate_count'] for i in ids])) if n else None)
        if n:assert abs(result['accuracy']+result['shortlisted_wrong']+result['below25']-1)<1e-12
        families.append(result)
    result=dict(model='R13: R6 + R8 + familias',evaluation_molecules=len(rows),family_annotated_any_level=sum(r['key'] in ann for r in rows),
        family_annotated_this_level=len(covered),not_classified_this_level=len(rows)-len(covered),families=families,
        family_count=len(families),families_with_cases=sum(f['n']>0 for f in families),
        family_assignments='Independent computational annotations from Zenodo 20042904; not human-curated truth',
        exact_identity='Competition identity: stereo removed, canonical tautomer, InChIKey14',
        probability='Observed mean exact-identification rate across three frozen runs; not calibrated future probability',
        family_recall_definition='Among molecules annotated in a family, fraction whose spectral head flags that family at sigmoid>=0.5; multiple labels allowed',
        public_midx_base_evaluated=False,exploratory_reused_panel=True,membership_can_overlap=True,
        training=False,scoring_data_unchanged=True,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'molecular_results.json',HERE/'reference_annotations.json',HERE/'family_probabilities.npz')})
    (HERE/'family_metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='families'},indent=2))
    for r in sorted(families,key=lambda r:-r['n']):print(r['name'].encode('ascii','replace').decode(),r['n'],'exact',None if r['accuracy'] is None else round(r['accuracy'],3),'family1',None if r['family_top1'] is None else round(r['family_top1'],3),'family3',None if r['family_top3'] is None else round(r['family_top3'],3))
if __name__=='__main__':main()
