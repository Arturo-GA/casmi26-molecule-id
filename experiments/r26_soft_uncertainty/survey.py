"""Metadata-only feasibility: query records not scored in R24/R25."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,time
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';R25=HERE.parent/'r25_discriminative_peak_reliability'
COND=['ingest_lib','instrument_type','adduct','ionization_mode','ce_key','molecular_formula']
ID=COND+['metric_key','normalized_smiles']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def h(x):return hashlib.sha256(('R26:'+str(x)).encode()).hexdigest()
def main():
    start=time.monotonic();out=HERE/'results';out.mkdir(exist_ok=True)
    assert not (out/'survey.json').exists(),'Do not replace the feasibility record'
    f=pd.read_parquet(OLD/'spectra_selected.parquet',columns=['row_id',*ID,'raw_hash','clean_peaks'])
    used=set()
    for p in read(OLD/'replicate_positive_pairs.json'):used.update(p['rows'])
    for p in read(OLD/'broad_pairs.json'):used.update(p['rows_a']+p['rows_b'])
    pp=read(R25/'panels.json')
    for p in pp:used.update(p['rows_a']+p['rows_b'])
    used_hash=set(f.loc[f.row_id.isin(used),'raw_hash'])
    f=f[f.clean_peaks>=5].sort_values('row_id').drop_duplicates(ID+['raw_hash']).copy()
    f['order']=f.raw_hash.map(h);f=f.sort_values(['order','row_id']);f['fresh']=~f.raw_hash.isin(used_hash)
    groups={k:g for k,g in f.groupby(ID,sort=False)}
    counts=f.groupby(ID).agg(records=('row_id','size'),fresh=('fresh','sum')).reset_index()
    sources=[]
    for source,g in counts.groupby('ingest_lib'):
        repeated=g[g.records>=2];fresh=repeated[repeated.fresh>=1]
        sources.append(dict(source=source,repeated_identities=repeated.metric_key.nunique(),repeated_formulas=repeated.molecular_formula.nunique(),
                            new_record_conditions=len(fresh),new_record_identities=fresh.metric_key.nunique(),new_record_formulas=fresh.molecular_formula.nunique()))
    seen=set();pairs=[]
    for p in pp:
        key=tuple(p[c] for c in COND);pair=key+(p['key_a'],p['key_b'])
        if pair in seen:continue
        seen.add(pair)
        aa=groups[key+(p['key_a'],p['smiles_a'])];bb=groups[key+(p['key_b'],p['smiles_b'])]
        na=aa[aa.fresh];nb=bb[bb.fresh]
        if min(len(aa),len(bb))<3 or min(len(na),len(nb))<1:continue
        qa=int(na.row_id.iloc[0]);qb=int(nb.row_id.iloc[0])
        ra=aa.loc[aa.row_id.ne(qa),'row_id'].iloc[:2].astype(int).tolist();rb=bb.loc[bb.row_id.ne(qb),'row_id'].iloc[:2].astype(int).tolist()
        # Other previously unused records may be references, but query content cannot be reused.
        if len(set(aa.raw_hash)&set(bb.raw_hash)):continue
        pairs.append(dict(**{c:p[c] for c in COND},key_a=p['key_a'],key_b=p['key_b'],smiles_a=p['smiles_a'],smiles_b=p['smiles_b'],
                          tanimoto=p['tanimoto'],pair_id=h(pair)[:20],reference_rows_a=ra,reference_rows_b=rb,query_a=qa,query_b=qb,
                          available_a=len(aa),available_b=len(bb),new_records_a=len(na),new_records_b=len(nb)))
    (HERE/'candidate_panels.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding='utf-8')
    panel_summaries=[]
    for source in sorted({p['ingest_lib'] for p in pairs}):
        ps=[p for p in pairs if p['ingest_lib']==source];formulas={p['molecular_formula'] for p in ps}
        c=counts[(counts.ingest_lib==source)&(counts.records>=2)&~counts.molecular_formula.isin(formulas)]
        panel_summaries.append(dict(source=source,pair_conditions=len(ps),formulas=len(formulas),identities=len({p[k] for p in ps for k in ('key_a','key_b')}),
            queries=len({p[k] for p in ps for k in ('query_a','query_b')}),unique_pairs=len({tuple(sorted((p['key_a'],p['key_b']))) for p in ps}),
            calibration_conditions_outside_evaluation_formulas=len(c),calibration_formulas=c.molecular_formula.nunique()))
    report=dict(status='METADATA_ONLY_FEASIBILITY',utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start,
        sources=sources,panels=panel_summaries,previously_scored_rows=len(used),previously_scored_content_hashes=len(used_hash),
        distinction='New spectral records relative to R24/R25, not new molecular identities or confirmed independent acquisitions.',
        spectral_scores_computed=False,reserved_panels_read=False,gpu=False)
    (out/'survey.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
