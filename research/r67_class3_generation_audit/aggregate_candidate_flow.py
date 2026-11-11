"""Count exact-representation retention by source; no label joins or identities emitted."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
from collections import Counter
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def keys(values):
    return set(map(str,values))

def main():
    results={}
    for label,folder,baseline,context in [
      ('R10_0479','r10_r8_confirmation_0479_gpu','r10_baseline_0479.csv','r10_candidate_context.json'),
      ('R61_bridge96_0480','r61_full_base_bridge96','r61_baseline_0480_masked.csv','r61_candidate_context.json')]:
        p=ROOT/'experiments'/folder/'output'
        final=pd.read_csv(p/baseline,dtype=str,keep_default_na=False)
        finalmap={mid:keys(s.split(';')) for mid,s in final.itertuples(index=False)}
        contextmap=json.loads((p/context).read_text())
        count=Counter();rows=[]
        for mid,strings in contextmap.items():
            pool=keys(strings);f=finalmap[mid]
            count.update(context_raw_occurrences=len(strings),context_representation_occurrences=len(pool),final_representation_occurrences=len(f),context_in_final=len(pool&f),context_not_final=len(pool-f),final_not_context=len(f-pool))
        record={'all_context':dict(count),'generation_provenance_available':False}
        if (p/'e004_candidate_inputs.json').is_file():
            evidence=json.loads((p/'e004_candidate_inputs.json').read_text());channels={}
            for channel,mp in evidence.items():
                c=Counter();uniqueonly=Counter()
                for mid,vals in mp.items():
                    if channel=='engine2':vals=vals['smiles']
                    elif channel=='pubchem':vals=vals['pc']
                    elif channel=='fusion_overflow':vals=[v['smiles'] if isinstance(v,dict) else v for v in vals]
                    pool=keys(vals);f=finalmap[mid]
                    c.update(raw_occurrences=len(vals),representation_occurrences=len(pool),in_final=len(pool&f),not_final=len(pool-f))
                    uniqueonly.update(queries=len([1]),queries_with_any_final=int(bool(pool&f)),queries_with_all_retained=int(bool(pool) and pool<=f))
                channels[channel]={**dict(c),**dict(uniqueonly)}
            record['channels']=channels
            frozen=pd.read_csv(p/'submission_baseline0465.csv',dtype=str,keep_default_na=False)
            compare=Counter()
            for mid,s in frozen.itertuples(index=False):
                before=keys(s.split(';'));after=finalmap[mid]
                compare.update(queries_with_set_change=int(before!=after),candidates_added=len(after-before),candidates_removed=len(before-after))
            record['frozen_to_final_set_changes']=dict(compare)
        results[label]=record
    results['audit']={'matching':'EXACT_SMILES_STRING_ONLY','targets_read':False,'generation_identified':False,'note':'Source channels overlap. Aliases can count as different representations. Not metric-identity or generated-candidate counts. Expensive optional full canonicalization was cancelled before producing results.'}
    (HERE/'CANDIDATE_FLOW_COUNTS.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
