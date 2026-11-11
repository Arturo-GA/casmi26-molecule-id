"""Read allowed prior outputs only; print schema/counts, never identities or outcomes."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json, hashlib, re
from collections import Counter
import pyarrow.parquet as pq
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ALLOWED={
 'R10_0479':ROOT/'experiments/r10_r8_confirmation_0479_gpu/output',
 'R61_bridge96_0480':ROOT/'experiments/r61_full_base_bridge96/output',
}
KNOWN_FILES=[
 'neural_candidate_features.parquet','frozen_candidate_evidence.parquet',
 'outsider_evidence.parquet','outsider_neural_features.parquet',
 'r10_candidate_context.json','r61_candidate_context.json','e004_candidate_inputs.json',
 'v43_execution_receipt.json','r10_baseline_0479.csv','r61_baseline_0480_masked.csv',
 'submission_baseline0465.csv',
]
SAFE_FIELDS={'pid','pids','formula','forms','smiles','keys','key','scs','score','scores',
 'pc','prefusion','fusion_overflow','base_tail','engine2','pubchem','lib_max',
 'source','generated','n_generated','n_gen','generation','derivation','gen',
 'status','stages','main_errors','placeholder_rows'}

def scan(obj):
    result=Counter();matched_keys=Counter()
    def visit(value,parent=''):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in SAFE_FIELDS:matched_keys[key]+=1
                if key.lower() in ('pid','pids'):
                    values=item if isinstance(item,list) else [item]
                    result['pid_fields']+=1
                    result['negative_pid_values']+=sum(isinstance(x,(int,float)) and x<0 for x in values)
                visit(item,key)
        elif isinstance(value,list):
            for item in value:visit(item,parent)
        elif isinstance(value,str):
            result['strings_scanned']+=1
            result['gen_marker_strings']+=int('|gen' in value)
    visit(obj)
    return dict(result),dict(matched_keys)

def main():
    out={}
    for label,folder in ALLOWED.items():
        data={}
        for name in KNOWN_FILES:
            path=folder/name
            if not path.is_file():continue
            entry={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            if path.suffix=='.parquet':
                f=pq.ParquetFile(path)
                entry['rows']=f.metadata.num_rows
                entry['columns']={field.name:str(field.type) for field in f.schema_arrow}
                cols=[x for x in ['molecule_id','smiles','source','baseline_rank','main_rank','prefusion_rank','engine2_rank','pubchem_rank','pid','formula','forms'] if x in f.schema_arrow.names]
                q=pq.read_table(path,columns=cols,use_threads=False).to_pandas(use_threads=False)
                if 'molecule_id' in q:entry['queries']=int(q.molecule_id.nunique())
                if 'smiles' in q:entry['unique_smiles']=int(q.smiles.nunique())
                if 'source' in q:entry['source_counts']={str(k):int(v) for k,v in q.source.value_counts().items()}
                entry['rank_presence']={c:int(q[c].gt(0).sum()) for c in cols if c.endswith('_rank')}
                entry['generation_metadata_columns']=[c for c in f.schema_arrow.names if re.search(r'gen|pid|deriv|parent|edit|formula',c)]
            elif path.suffix=='.csv':
                q=pd.read_csv(path,dtype=str,keep_default_na=False)
                entry.update(rows=len(q),columns=list(q.columns))
                if 'smiles' in q:
                    entries=q.smiles.str.split(';')
                    entry['candidate_count_distribution']=dict(sorted(Counter(map(len,entries)).items()))
                    entry['gen_marker_strings']=int(q.smiles.str.contains('|gen',regex=False).sum())
            else:
                obj=json.loads(path.read_text())
                entry['type']=type(obj).__name__
                entry['top_count']=len(obj) if isinstance(obj,(list,dict)) else None
                entry['scan_counts'],entry['safe_field_occurrences']=scan(obj)
                if 'candidate_context' in name:
                    entry['candidates_per_query_distribution']=dict(sorted(Counter(map(len,obj.values())).items()))
                elif name=='e004_candidate_inputs.json':
                    entry['top_fields']=[key for key in obj if key in SAFE_FIELDS]
                    entry['top_field_counts']={k:len(v) for k,v in obj.items() if k in SAFE_FIELDS and isinstance(v,(list,dict))}
            data[name]=entry
        out[label]=data
    (HERE/'OUTPUT_SCHEMA_COUNTS.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
