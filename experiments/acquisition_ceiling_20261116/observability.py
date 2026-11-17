"""AC02 fixed exact-reference, source-and-instrument transfer ceiling."""
import census as C
from audit12 import save
from itertools import permutations
import json,math,time
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

HERE=C.HERE
SOURCES=['Fiocruz','Washington_State_Univ']
KEYS=['BGEBZHIAGXMEMV','QXKHYNVANLEOEG']
ENERGIES=[10.,20.,40.]
PERMS=list(permutations(range(3)))
EPS=1e-12
def cosine(a,b):
    a=np.asarray(a).ravel();b=np.asarray(b).ravel()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denom) if denom else 0.
def normalize(matrix):
    total=matrix.sum(axis=1,keepdims=True)
    return np.divide(matrix,total,out=np.zeros_like(matrix),where=total>0)
def scores(q,r):
    return dict(T=cosine(np.diff(q,axis=0),np.diff(r,axis=0)),
        A=cosine(q.mean(axis=0),r.mean(axis=0)),
        B=max(cosine(a,b) for a in q for b in r))
def assess(row,arm):
    true=row['query_key'];other=next(k for k in KEYS if k!=true)
    margin=row['candidate_scores'][true][arm]-row['candidate_scores'][other][arm]
    return dict(correct=margin>EPS,tie=abs(margin)<=EPS,margin=margin)
def main():
    affinity=C.windows_cpu_affinity()
    audit=C.read_json('experiments/acquisition_ceiling_20261116/AC02_AUDIT.json')
    assert audit['status']=='ADMISSIBLE_DOCUMENTED_SOURCE_INSTRUMENT_TRANSFER'
    data=C.path('experiments/acquisition_ceiling_20261116/data/ac02_records.json')
    assert C.digest(data)==audit['pins']['data_sha256']
    records=json.loads(data.read_text(encoding='utf-8'))
    assert len(records)==12
    # Fixed synthetic sanity checks, not mirrors of biological outcomes.
    example=np.eye(3)
    assert cosine(np.diff(example,axis=0),np.diff(example,axis=0))>1-EPS
    assert cosine(np.diff(example[::-1],axis=0),np.diff(example,axis=0))<1-EPS
    for perm in PERMS:
        sc=scores(example[list(perm)],example)
        assert abs(sc['A']-1)<EPS and abs(sc['B']-1)<EPS
    mass_values=sorted(set(m for r in records for m in r['mz']))
    groups=[]
    for m in mass_values:
        if not groups or m-groups[-1][0]>.01:groups.append([m])
        else:groups[-1].append(m)
    assert all(max(g)-min(g)<=.01+1e-12 for g in groups)
    where={m:i for i,g in enumerate(groups) for m in g}
    matrices={};ids={}
    for source in SOURCES:
        for key in KEYS:
            matrix=np.zeros((3,len(groups)));these=[]
            for e,energy in enumerate(ENERGIES):
                rr=[r for r in records if (r['source'],r['key'],r['energy_eV'])==(source,key,energy)]
                assert len(rr)==1;r=rr[0];these.append(r['record_id'])
                for m,value in zip(r['mz'],r['intensity']):matrix[e,where[m]]+=value
                assert abs(matrix[e].sum()-sum(r['intensity']))<1e-6
            matrices[(source,key)]=normalize(matrix);ids[(source,key)]=these
    # Isomer-invariant theoretical monoisotopic [M+H]+, never observed precursor.
    neutral=12*12.+8*1.00782503223+4*15.99491461957
    precursor=neutral+1.007276466621
    precursor_groups=[i for i,g in enumerate(groups) if any(abs(m-precursor)<=.02 for m in g)]
    keep=[i for i in range(len(groups)) if i not in precursor_groups]
    all_trials=[]
    for mode in ['all_peaks','without_monoisotopic_precursor']:
        mm=matrices if mode=='all_peaks' else {k:normalize(v[:,keep]) for k,v in matrices.items()}
        for reference,query in [(SOURCES[0],SOURCES[1]),(SOURCES[1],SOURCES[0])]:
            assert not set(sum((ids[(reference,k)] for k in KEYS),[]))&set(sum((ids[(query,k)] for k in KEYS),[]))
            for key in KEYS:
                baseline=None
                for perm in PERMS:
                    q=mm[(query,key)][list(perm)]
                    candidate_scores={k:scores(q,mm[(reference,k)]) for k in KEYS}
                    if baseline is None:baseline=candidate_scores
                    for k in KEYS:
                        for arm in ['A','B']:assert abs(candidate_scores[k][arm]-baseline[k][arm])<EPS
                    all_trials.append(dict(mode=mode,reference_source=reference,query_source=query,
                        query_key=key,query_record_ids=ids[(query,key)],
                        permutation=list(perm),energy_order_eV=[ENERGIES[i] for i in perm],
                        real_order=perm==(0,1,2),candidate_scores=candidate_scores))
    scores_path=save('data/ac02_scores.json',all_trials)
    save('AC02_SCORES_FREEZE.json',dict(protocol_sha256=C.digest(HERE/'AC02_PROTOCOL.txt'),
        note_sha256=C.digest(HERE/'AC02_SCORING_NOTE.txt'),code_sha256=C.digest(HERE/'observability.py'),
        audit_sha256=C.digest(HERE/'AC02_AUDIT.json'),scores_sha256=C.digest(scores_path),
        labels_already_known=True,blind=False,model_training=False,mass_bins=len(groups),
        mass_grid_transductive=True,precursor_theoretical_mz=precursor,precursor_groups=precursor_groups,
        all_six_ce_permutations=True,order_independent_controls_invariant=True))
    report={}
    for mode in ['all_peaks','without_monoisotopic_precursor']:
        rows=[r for r in all_trials if r['mode']==mode]
        stats=[]
        for perm in PERMS:
            rrr=[r for r in rows if r['permutation']==list(perm)]
            assert len(rrr)==4
            stats.append(dict(permutation=list(perm),energy_order_eV=[ENERGIES[i] for i in perm],
                n_comparisons=4,correct={arm:sum(assess(r,arm)['correct'] for r in rrr) for arm in ['T','A','B']},
                by_direction={s:dict(n=2,correct={arm:sum(assess(r,arm)['correct'] for r in rrr if r['reference_source']==s)
                    for arm in ['T','A','B']}) for s in SOURCES},
                per_query=[dict(query_source=r['query_source'],query_key=r['query_key'],
                    metrics={arm:assess(r,arm) for arm in ['T','A','B']}) for r in rrr]))
        real=stats[0];nulls=stats[1:]
        no_losses=all(not any(q['metrics'][a]['correct'] for a in ['A','B']) or q['metrics']['T']['correct'] for q in real['per_query'])
        gates=dict(top1_above_average=real['correct']['T']>real['correct']['A'],
            top1_above_best_view=real['correct']['T']>real['correct']['B'],
            top1_above_each_other_five_orders=real['correct']['T']>max(s['correct']['T'] for s in nulls),
            no_control_correct_losses=no_losses,
            benefit_in_each_direction=all(d['correct']['T']>d['correct']['A'] and d['correct']['T']>d['correct']['B']
                for d in real['by_direction'].values()))
        report[mode]=dict(decision='GO_NEXT_OBSERVABILITY_DIAGNOSTIC' if all(gates.values()) else 'NO_GO_THIS_ORDER_OBSERVABLE',
            gates=gates,permutations=stats,order_independent_controls_saturated=real['correct']['A']==real['correct']['B']==4)
    assert time.process_time()-C.CPU_START<120 and C.peak_working_set_bytes()<1024**3
    summary=dict(status='completed_exact_reference_source_instrument_transfer_ceiling',
        primary_decision=report['all_peaks']['decision'],result=report,
        units=dict(structural_pairs=1,unique_structures=2,source_instrument_series=4,
            reciprocal_comparisons=4,independent_replicates_claimed=0),
        mass_bins=len(groups),precursor_theoretical_mz=precursor,precursor_removed_group_count=len(precursor_groups),
        limits=['Exact references for both structures; no de novo inference or B* validation',
            'Different Bruker maXis and Agilent6520; equal eV is not energy-equivalent',
            'Mass grid constructed from all twelve unlabeled spectra (transductive)',
            'Signed changes in relative intensity; no causal fragment tree or kinetic rate',
            'No raw files or scan-level replicate independence established',
            'Precursor ablation excludes monoisotopic neighborhood only, not entire isotope envelope',
            'One pair with known identities; permutations/reciprocal directions are not independent samples'],
        resources=dict(cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.START,
            peak_working_set_bytes=C.peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    save('AC02_SUMMARY.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='result'},ensure_ascii=False))
    for mode,r in report.items():print(mode,json.dumps(dict(gates=r['gates'],counts=[p['correct'] for p in r['permutations']]),ensure_ascii=False))
if __name__=='__main__':main()
