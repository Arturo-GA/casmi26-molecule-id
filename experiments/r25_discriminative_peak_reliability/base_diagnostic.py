"""Retrospective component audit on R10's unchanged final top25, no new inference."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R10=HERE.parent/'r10_r8_confirmation_0479_gpu';OUT=HERE/'results';sys.path.insert(0,str(HERE))
from evaluate import summary
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def win(a,b):return float(a>b+1e-12)+.5*float(abs(a-b)<=1e-12)
def main():
    start=time.monotonic();features=pd.read_parquet(R10/'output/neural_candidate_features.parquet')
    labels=read(R10/'upload/confirmation_labels.json');assert len(labels)==384
    final=pd.read_csv(R10/'output/r10_baseline_0479.csv',dtype=str).set_index('molecule_id')
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);props={}
    for smi in features.smiles.unique():
        mol=Chem.MolFromSmiles(smi);assert mol is not None
        props[smi]=(rdMolDescriptors.CalcMolFormula(mol),gen.GetFingerprint(mol))
    components={'final':'final_rank','frozen':'baseline_rank','engine1':'main_rank','prefusion':'prefusion_rank','engine2':'engine2_rank','pubchem':'pubchem_rank','ice':'ice','glacier':'gl','neural':'neural_score','neural_cos':'neural_cos','neural_fp':'neural_fp'}
    ranks={'final','frozen','engine1','prefusion','engine2','pubchem'}
    pairs=[];truth_present=0;missing=0;ineligible=0;nearpresent=set();baseline_rr=[]
    for lab in labels:
        mid=lab['molecule_id'];f=features[features.molecule_id==mid].copy()
        ss=final.loc[mid,'smiles'].split(';');assert len(ss)<=25 and set(ss)==set(f.smiles)
        f['final_rank']=f.smiles.map({s:i+1 for i,s in enumerate(ss)})
        truth=f[f.metric_key==lab['key']]
        if not len(truth):missing+=1;baseline_rr.append(0.);continue
        assert len(truth)==1;truth_present+=1;t=truth.iloc[0];baseline_rr.append(1/float(t.final_rank))
        tfp=props[t.smiles][1];formula=props[t.smiles][0]
        for c in f.itertuples():
            if c.metric_key==lab['key'] or props[c.smiles][0]!=formula:continue
            tan=float(DataStructs.TanimotoSimilarity(tfp,props[c.smiles][1]))
            if tan<.65:continue
            nearpresent.add(mid)
            rec=dict(query=mid,formula=formula,scaffold=lab['scaffold'],truth_key=lab['key'],rival_key=c.metric_key,tanimoto=tan)
            for method,col in components.items():
                a=float(t[col]);b=float(getattr(c,col))
                available=bool(np.isfinite(a) and np.isfinite(b))
                if method in ranks:available &= a>0 and b>0;a=-a;b=-b
                if method.startswith('neural'):available &= bool(t.neural_ok) and bool(c.neural_ok)
                rec[method+'_available']=available;rec[method+'_win']=win(a,b) if available else .5
                rec[method+'_truth']=a if available else np.nan;rec[method+'_rival']=b if available else np.nan
            pairs.append(rec)
    assert missing==133 and truth_present==251
    assert abs(float(np.mean(baseline_rr))-.42149379102628987)<1e-12
    pf=pd.DataFrame(pairs);pf.to_parquet(OUT/'r10_near_isomer_pairs.parquet',index=False)
    report=[]
    def aggregates(g,column):return g.groupby(['formula','query'])[column].mean().groupby('formula').mean()
    common=pf[pf.neural_available&pf.ice_available&pf.glacier_available]
    for method in components:
        available=pf[pf[method+'_available']]
        x=pf.copy();x['delta_vs_final']=x[method+'_win']-x.final_win
        av=available.copy();av['delta_vs_final']=av[method+'_win']-av.final_win
        report.append(dict(component=method,pairs=len(pf),available_pairs=len(available),available_queries=available['query'].nunique(),
             coverage=float(pf[method+'_available'].mean()),all_pairs_missing_treated_as_abstention=summary(aggregates(pf,method+'_win')),
             available_only=summary(aggregates(available,method+'_win')) if len(available) else None,
             available_delta_vs_final=summary(aggregates(av,'delta_vs_final')) if len(available) else None,
             common_neural_ice_gl=summary(aggregates(common,method+'_win')) if len(common) and method in ['final','frozen','neural','neural_cos','neural_fp','ice','glacier'] else None,
             available_corrected_pairs=int(((available[method+'_win']==1)&(available.final_win==0)).sum()),
             available_damaged_pairs=int(((available[method+'_win']==0)&(available.final_win==1)).sum())))
    result=dict(status='RETROSPECTIVE_SAME_POOL_COMPONENT_DIAGNOSTIC',queries_total=384,true_in_final25=251,true_missing=133,
       queries_with_near_same_formula_rival=len(nearpresent),pairs=len(pf),formulas=pf.formula.nunique(),
       common_neural_ice_gl_pairs=len(common),common_neural_ice_gl_queries=common['query'].nunique(),
       reconstructed_final_mrr=float(np.mean(baseline_rr)),components=report,seconds=time.monotonic()-start,
       no_per_peak_attribution=True,limitations=['R10 is historical external GNPS with no usable CE, not Enveda timsTOF.','Conditional on truth already retrieved and a structurally near rival.','Missing component score is abstention .5 only for accounting, never fabricated evidence.','Available-only figures have different populations; common subset supplied for matched comparison.','No weights chosen, no training, no candidate insertion, no hidden test claim.'],
       hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R10/'output/neural_candidate_features.parquet',R10/'upload/confirmation_labels.json',R10/'output/r10_baseline_0479.csv',Path(__file__)]})
    (OUT/'r10_component_diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('hashes','components')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
