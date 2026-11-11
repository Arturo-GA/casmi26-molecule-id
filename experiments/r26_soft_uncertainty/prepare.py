"""Freeze R26 reference/query/calibration separation using metadata only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,time
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';R25=HERE.parent/'r25_discriminative_peak_reliability'
COND=['ingest_lib','instrument_type','adduct','ionization_mode','ce_key','molecular_formula'];ID=COND+['metric_key','normalized_smiles']
def h(x):return hashlib.sha256(('R26:'+str(x)).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    start=time.monotonic();assert not (HERE/'prepared_manifest.json').exists()
    save(HERE/'protocol_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(HERE/'PROTOCOL.txt'),prepare_sha256=sha(Path(__file__)),scores_computed=False))
    f=pd.read_parquet(OLD/'spectra_selected.parquet',columns=['row_id',*ID,'raw_hash','clean_peaks'])
    collisions=set(f.groupby('raw_hash').metric_key.nunique().loc[lambda x:x>1].index)
    p0=read(HERE/'candidate_panels.json');queries={p[k] for p in p0 for k in ('query_a','query_b')}
    query_hashes=set(f.loc[f.row_id.isin(queries),'raw_hash'])
    f=f[(f.clean_peaks>=5)&~f.raw_hash.isin(collisions)].sort_values('row_id').drop_duplicates(ID+['raw_hash']).copy()
    f['order']=f.raw_hash.map(h);f=f.sort_values(['order','row_id']);index=f.set_index('row_id')
    groups={k:g for k,g in f.groupby(ID,sort=False)};panels=[];dropped=[]
    for p in p0:
        if p['query_a'] not in index.index or p['query_b'] not in index.index:
            dropped.append(dict(pair_id=p['pair_id'],reason='query_content_collision'));continue
        key=tuple(p[c] for c in COND)
        a=groups[key+(p['key_a'],p['smiles_a'])];b=groups[key+(p['key_b'],p['smiles_b'])]
        a=a[~a.raw_hash.isin(query_hashes)];b=b[~b.raw_hash.isin(query_hashes)]
        if min(len(a),len(b))<2:
            dropped.append(dict(pair_id=p['pair_id'],reason='insufficient_references_after_global_query_exclusion'));continue
        panels.append(dict(p,reference_rows_a=a.row_id.iloc[:2].astype(int).tolist(),reference_rows_b=b.row_id.iloc[:2].astype(int).tolist()))
    formulas={p['molecular_formula'] for p in panels};identities={p[k] for p in panels for k in ('key_a','key_b')};sources={p['ingest_lib'] for p in panels}
    calibration=[]
    for key,g in groups.items():
        meta=dict(zip(ID,key))
        if meta['ingest_lib'] not in sources or meta['molecular_formula'] in formulas or meta['metric_key'] in identities:continue
        g=g[~g.raw_hash.isin(query_hashes)]
        if len(g)<2:continue
        calibration.append(dict(**meta,rows=g.row_id.iloc[:2].astype(int).tolist(),group_id=h(key)[:20],
                                split='validation' if int(h(meta['molecular_formula'])[:8],16)%5==0 else 'fit'))
    calibration=sorted(calibration,key=lambda g:g['group_id'])[:3000]
    for p in panels:
        assert not set(p['reference_rows_a']+p['reference_rows_b'])&queries
        assert not set(index.loc[p['reference_rows_a']+p['reference_rows_b'],'raw_hash'])&query_hashes
    for g in calibration:assert not set(index.loc[g['rows'],'raw_hash'])&query_hashes
    assert len(formulas)>=1 and len({g['molecular_formula'] for g in calibration if g['split']=='fit'})>=30
    save(HERE/'panels.json',panels);save(HERE/'calibration.json',calibration)
    summary=dict(pair_conditions=len(panels),formulas=len(formulas),identities=len(identities),
                 unique_pairs=len({tuple(sorted((p['key_a'],p['key_b']))) for p in panels}),
                 distinct_queries=len({p[k] for p in panels for k in ('query_a','query_b')}),
                 calibration_groups=len(calibration),calibration_fit_formulas=len({g['molecular_formula'] for g in calibration if g['split']=='fit'}),
                 calibration_validation_formulas=len({g['molecular_formula'] for g in calibration if g['split']=='validation'}))
    save(HERE/'prepared_manifest.json',dict(status='FROZEN_BEFORE_SCORES',utc=datetime.now(timezone.utc).isoformat(),summary=summary,dropped=dropped,
         seconds=time.monotonic()-start,files={n:sha(HERE/n) for n in ['PROTOCOL.txt','protocol_freeze.json','panels.json','calibration.json']},
         source_sha256=read(OLD/'prepared_manifest.json')['files']['spectra_selected.parquet'],no_reserved_panels_read=True))
    save(HERE/'state.json',dict(status='PREPARED',utc=datetime.now(timezone.utc).isoformat(),gpu=False,cpu_threads=1,R21_R22='PAUSED',summary=summary))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
