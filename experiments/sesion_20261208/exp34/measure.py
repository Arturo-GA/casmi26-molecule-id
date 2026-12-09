"""Freeze blind library votes, then measure them against authenticated rankings."""

from collections import Counter, defaultdict
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from inventory import ADDUCTS, BASE, HERE, KEY, PANELS, ROOT, digest, query_panels, read, write

sys.path.insert(0,str(ROOT/'exp29'))
from copy_audit import compare, sketch, vector
sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import rank, summarize

PARITY=ROOT/'exp19/competition_candidate/parity'
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
ARM_KEYS=('spectral','precursor','unique_identity')


def fragment_vector(mz,intensity,precursor):
    x,y=vector(mz,intensity)
    keep=x<=precursor-1.5
    return x[keep],y[keep]


def cosine(x,a,y,b,shifts=(0.,)):
    candidates={}
    for shift in shifts:
        starts=np.searchsorted(y,x-shift-.01)
        stops=np.searchsorted(y,x-shift+.01,side='right')
        for i in np.flatnonzero(starts!=stops):
            for j in range(starts[i],stops[i]):
                candidates[(i,j)]=float(a[i]*b[j])
    used_query,used_ref=set(),set()
    score=0.
    for (i,j),product in sorted(candidates.items(),key=lambda pair:(-pair[1],pair[0])):
        if i not in used_query and j not in used_ref:
            score+=product
            used_query.add(i)
            used_ref.add(j)
    return min(1.,score/(np.linalg.norm(a)*np.linalg.norm(b))),len(used_query)


def load_source():
    path=HERE/'source_spectra.parquet'
    receipt=read(HERE/'fetch_receipt.json')
    if digest(path)!=receipt['subset_sha256']:
        raise ValueError('Source spectrum receipt differs')
    source=pd.read_parquet(path)
    extra=HERE/'extra_spectra.parquet'
    if extra.exists():
        if digest(extra)!=read(HERE/'extra_receipt.json')['sha256']:
            raise ValueError('Supplementary catalogue receipt differs')
        source=pd.concat([source,pd.read_parquet(extra)],ignore_index=True)
    refs={adduct:[] for adduct in ADDUCTS}
    counts=Counter()
    seen=set()
    for row in source.sort_values('TITLE').itertuples(index=False):
        x,y=fragment_vector(row.mz,row.intensity,row.PRECURSOR_MZ)
        if len(x)<6:
            counts['fewer_than_six_usable_fragments']+=1
            continue
        key=(row.metric_key,row.ADDUCT,round(row.PRECURSOR_MZ,6),sketch(x,y))
        if key in seen:
            counts['duplicate_reference_spectra']+=1
            continue
        seen.add(key)
        refs[row.ADDUCT].append((row,x,y,vector(row.mz,row.intensity)))
        counts[f'kept_{row.track}']+=1
    return refs,counts


def match_query(scans,refs):
    potential,discarded=[],{}
    for scan in scans.itertuples(index=False):
        if scan.adduct not in refs:
            continue
        x,y=fragment_vector(scan.ms2_mzs,scan.ms2_normalized_intensities,scan.precursor_mz)
        if len(x)<6:
            continue
        qa=vector(scan.ms2_mzs,scan.ms2_normalized_intensities)
        root_y=np.sqrt(y)
        for ref,rx,ry,ra in refs[scan.adduct]:
            delta=scan.precursor_mz-ref.PRECURSOR_MZ
            if abs(delta)>50:
                continue
            ppm=abs(delta)/scan.precursor_mz*1e6
            reason=compare(*qa,*ra) if abs(delta)<=1 else []
            if reason:
                discarded[ref.TITLE]=reason
                continue
            potential.append((scan.spectrum_id,ref,x,root_y,rx,np.sqrt(ry),delta,ppm))
    exact,analogue={},{}
    for scan,ref,x,y,rx,ry,delta,ppm in potential:
        if ref.TITLE in discarded:
            continue
        result=exact if ppm<=10 else analogue
        mods=(0.,) if ppm<=10 else (0.,delta)
        score,matched=cosine(x,y,rx,ry,mods)
        current=result.get(ref.metric_key)
        record=dict(metric_key=ref.metric_key,smiles=ref.SMILES,score=score,matched=matched,
                    precursor_ppm=ppm,delta_mz=delta,reference=ref.TITLE,source=ref.track,scan=scan)
        if current is None or (score,matched,-ppm)>(current['score'],current['matched'],-current['precursor_ppm']):
            record['nearest_precursor_ppm']=min(ppm,current['nearest_precursor_ppm']) if current else ppm
            result[ref.metric_key]=record
        else:
            current['nearest_precursor_ppm']=min(ppm,current['nearest_precursor_ppm'])
    exact=sorted(exact.values(),key=lambda r:(-r['score'],r['metric_key']))
    analogues=sorted(analogue.values(),key=lambda r:(-r['score'],r['metric_key']))
    near=sorted(exact,key=lambda r:(r['nearest_precursor_ppm'],r['metric_key']))
    prediction={name:None for name in ARM_KEYS}
    if exact:
        a=exact[0]
        margin=a['score']-(exact[1]['score'] if len(exact)>1 else 0)
        if a['score']>=.8 and a['matched']>=6 and margin>=.05:
            prediction['spectral']=a['metric_key']
        if len(exact)==1:
            prediction['unique_identity']=a['metric_key']
        if len(near)==1 or near[1]['nearest_precursor_ppm']-near[0]['nearest_precursor_ppm']>.1:
            prediction['precursor']=near[0]['metric_key']
    return dict(exact=exact,analogue_count=len(analogues),analogues=analogues[:5],
                copied_reference_scans=discarded,prediction=prediction)


def predict():
    refs,counts=load_source()
    paths=[]
    for name,scans in query_panels().items():
        output={mid:match_query(group,refs) for mid,group in scans.groupby('molecule_id')}
        path=HERE/f'{name}_blind.json'
        write(path,output)
        paths.append(path)
        print(name,len(output),Counter(arm for row in output.values() for arm,key in row['prediction'].items()
                                        if key is not None),flush=True)
    paths.extend(HERE/name for name in ('protocol.json','measure.py','source_spectra.parquet','fetch_receipt.json'))
    paths.extend(p for p in (HERE/'extra_spectra.parquet',HERE/'extra_receipt.json') if p.exists())
    write(HERE/'blind_freeze.json',dict(source_qa=counts,files={path.name:digest(path) for path in paths}))


def incumbent(panel):
    source=BASE[panel]/'replay_ranked.csv'
    audit=read(source.with_name('replay_audit.json'))
    queries=PANELS[panel]/'blind/casmi_blind_panel.parquet'
    improved=PARITY/f'{panel}_head_tail.csv'
    verified=read(PARITY/'receipt.json')[panel]['head_tail']
    if (digest(source)!=audit['final_sha'] or digest(queries)!=audit['query_sha'] or
            digest(source)!=verified['source_sha256'] or digest(improved)!=verified['output_sha256']):
        raise ValueError('Unauthenticated incumbent ranks')
    result={}
    for name,file in (('base531',source),('exp19',improved)):
        frame=pd.read_csv(file,keep_default_na=False,dtype=str)
        result[name]={mid:[KEY(s.strip()) for s in slist.split(';') if s.strip()]
                      for mid,slist in frame.itertuples(index=False)}
        if len(frame)!=len(result[name]) or any(len(values)>25 for values in result[name].values()):
            raise ValueError('Malformed incumbent ranks')
    return result


def eval_panel(panel,blind):
    inc=incumbent(panel)
    gold={r['molecule_id']:r for r in read(PANELS[panel]/'labels.json')}
    if set(blind)!=set(gold) or any(set(listing)!=set(gold) for listing in inc.values()):
        raise ValueError('Unequal baseline and answer IDs')
    discarded=set()
    if panel=='rypar':
        qc=read(PANELS[panel]/'label_qc.json')
        if qc['blind_panel_sha256']!=digest(PANELS[panel]/'blind/casmi_blind_panel.parquet'):
            raise ValueError('Rypar anti-label-artifact QC changed')
        discarded={row['molecule_id'] for row in qc['exclude_from_sensitivity']}
    totals=Counter()
    by_source=defaultdict(Counter)
    reciprocal=[]
    paired=[]
    relevant_analogues=[]
    for mid,row in blind.items():
        if mid in discarded:
            continue
        key=gold[mid]['truth_metric_key']
        totals['queries']+=1
        totals['copied_reference_scan_pairs']+=len(row['copied_reference_scans'])
        totals['queries_with_eligible_references']+=bool(row['exact'])
        exact=next((r for r in row['exact'] if r['metric_key']==key),None)
        true_rank=sum(r['score']>=exact['score'] for r in row['exact']) if exact is not None else 0
        totals['queries_with_positive_candidate_window']+=true_rank>0
        totals['standalone_top1']+=true_rank==1
        totals['standalone_top25']+=0<true_rank<=25
        reciprocal.append(1/true_rank if 0<true_rank<=25 else 0.)
        for source in {item['source'] for item in row['exact']}:
            by_source[source]['represented_queries']+=1
        if exact is not None:
            by_source[exact['source']]['correct_connectivity_in_window']+=1
        for arm,choice in row['prediction'].items():
            totals[f'{arm}_proposals']+=choice is not None
            totals[f'{arm}_correct']+=choice==key
            if arm=='spectral' and choice is not None:
                by_source[row['exact'][0]['source']]['eligible_spectral_votes']+=1
                by_source[row['exact'][0]['source']]['correct_spectral_votes']+=choice==key
            for name,listing in inc.items():
                original=listing[mid]
                inserted=choice is not None and choice not in original
                after=(original[:2]+[choice]+original[2:])[:25] if inserted else original
                paired.append(dict(panel=panel,molecule_id=mid,name=gold[mid]['name'],arm=arm,reference=name,
                                   original_rank=rank(original,key),final_rank=rank(after,key),insertions=int(inserted),
                                   proposed_key=choice,choice_exact=choice==key))
        analogs=[a for a in row['analogues'] if a['score']>=.8 and a['matched']>=6]
        if analogs:
            truth_fp=FP.GetFingerprint(Chem.MolFromSmiles(gold[mid].get('smiles') or gold[mid]['truth_smiles']))
            top=analogs[0]
            sim=DataStructs.TanimotoSimilarity(truth_fp,FP.GetFingerprint(Chem.MolFromSmiles(top['smiles'])))
            relevant_analogues.append(dict(panel=panel,molecule_id=mid,name=gold[mid]['name'],
                                           truth_morgan_tanimoto=sim,**top))
    frame=pd.DataFrame(paired)
    arms={}
    for (arm,ref),group in frame.groupby(['arm','reference']):
        metrics=summarize(group)
        metrics['rescue_names']=group.loc[group.original_rank.eq(0)&group.final_rank.gt(0),'name'].tolist()
        metrics['loss_names']=group.loc[group.original_rank.gt(0)&group.final_rank.eq(0),'name'].tolist()
        arms.setdefault(arm,{})[ref]=metrics
    return frame,dict(totals=totals,standalone_mrr=float(np.mean(reciprocal)),arms=arms,by_source=by_source,
                      analogues=relevant_analogues)


def score():
    freeze=read(HERE/'blind_freeze.json')
    if any(digest(HERE/name)!=expected for name,expected in freeze['files'].items()):
        raise ValueError('Blind predictions changed')
    reports,paired={},[]
    for panel in PANELS:
        rows,report=eval_panel(panel,read(HERE/f'{panel}_blind.json'))
        paired.append(rows)
        reports[panel]=report
    pd.concat(paired,ignore_index=True).to_csv(HERE/'paired.csv',index=False)
    write(HERE/'report.json',dict(blind_freeze_sha256=digest(HERE/'blind_freeze.json'),source_qa=freeze['source_qa'],panels=reports))
    print({panel:result['totals'] for panel,result in reports.items()},flush=True)


if __name__=='__main__':
    {'predict':predict,'score':score}[sys.argv[1]]()
