"""Metadata-only definition of two-record and held-third-record isomer panels."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,itertools,json,time
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';OUT=HERE/'results';OUT.mkdir(exist_ok=True)
COND=['ingest_lib','instrument_type','adduct','ionization_mode','ce_key','molecular_formula']
ID=COND+['metric_key','normalized_smiles']
def h(x):return hashlib.sha256(('R25:'+str(x)).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.monotonic();assert not (HERE/'panels.json').exists(),'Panel already frozen'
    (HERE/'protocol_freeze.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(HERE/'PROTOCOL.txt'),prepare_sha256=sha(Path(__file__))),indent=2))
    f=pd.read_parquet(OLD/'spectra_selected.parquet',columns=['row_id',*ID,'raw_hash','clean_peaks'])
    f=f[f.clean_peaks>=5].copy();f=f.sort_values('row_id').drop_duplicates(ID+['raw_hash'])
    f['row_order']=f.raw_hash.map(h);f=f.sort_values('row_order')
    count=f.groupby(ID).size().rename('n').reset_index();count=count[count.n>=2].copy()
    count['order']=count.normalized_smiles.map(h);count=count.sort_values('order').drop_duplicates(COND+['metric_key'])
    f=f.merge(count[ID],on=ID,validate='many_to_one')
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fps={};panels=[]
    for cond,g in f.groupby(COND,sort=True):
        representatives={str(k):gg.sort_values('row_order') for k,gg in g.groupby('metric_key')}
        keys=sorted(representatives,key=h)[:32]
        if len(keys)<2:continue
        for key in keys:
            smi=representatives[key].normalized_smiles.iloc[0]
            if smi not in fps:fps[smi]=gen.GetFingerprint(Chem.MolFromSmiles(smi))
        for a,b in itertools.combinations(keys,2):
            aa=representatives[a];bb=representatives[b];sa=aa.normalized_smiles.iloc[0];sb=bb.normalized_smiles.iloc[0]
            similarity=float(DataStructs.TanimotoSimilarity(fps[sa],fps[sb]))
            if similarity<.65:continue
            # Content collisions are not accepted as independent references.
            if set(aa.raw_hash)&set(bb.raw_hash):continue
            info=dict(zip(COND,cond));base=dict(**info,key_a=a,key_b=b,smiles_a=sa,smiles_b=sb,tanimoto=similarity,
                                           available_a=len(aa),available_b=len(bb),pair_id=h((cond,a,b))[:20])
            panels.append(dict(**base,arm='A_two_records',rows_a=aa.row_id.iloc[:2].astype(int).tolist(),rows_b=bb.row_id.iloc[:2].astype(int).tolist()))
            if min(len(aa),len(bb))>=3:
                panels.append(dict(**base,arm='B_held_third_record',rows_a=aa.row_id.iloc[:3].astype(int).tolist(),rows_b=bb.row_id.iloc[:3].astype(int).tolist()))
    (HERE/'panels.json').write_text(json.dumps(panels,ensure_ascii=False,indent=2),encoding='utf-8')
    table=pd.DataFrame(panels);summary=[]
    for (arm,source),g in table.groupby(['arm','ingest_lib']):
        summary.append(dict(arm=arm,source=source,pair_conditions=len(g),formula_groups=g.molecular_formula.nunique(),
                            identities=len(set(g.key_a)|set(g.key_b)),unique_pairs=len(set(zip(g.key_a,g.key_b)))))
    report=dict(status='PANELS_FROZEN_BEFORE_RULE_EVALUATION',utc=datetime.now(timezone.utc).isoformat(),panels=summary,
        seconds=time.monotonic()-start,files={'panels.json':sha(HERE/'panels.json'),'PROTOCOL.txt':sha(HERE/'PROTOCOL.txt'),
        'R24_spectra_selected.parquet':sha(OLD/'spectra_selected.parquet')},no_query_outcome_selection=True,no_reserved_panels_read=True)
    (HERE/'prepared_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
