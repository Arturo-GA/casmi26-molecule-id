"""Descriptive difficulty strata and prespecified single-energy contrasts."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE))
from evaluate import ci
from similarity import ranking_metrics,NAMES
def read(p):return json.loads(p.read_text())
def main():
    spectra=pd.read_parquet(HERE/'spectra_selected.parquet',columns=['row_id','normalized_smiles','metric_key']).set_index('row_id')
    z=np.load(OUT/'pair_cache.npz');scores={tuple(map(int,p)):v for p,v in zip(z['rows'],z['scores'])}
    opt=np.load(OUT/'optimal_pair_scores.npz');optimal={tuple(map(int,p)):float(v) for p,v in zip(opt['rows'],opt['scores'])}
    def sc(a,b):return scores[tuple(sorted((a,b)))]
    def ex(a,b):return optimal[tuple(sorted((a,b)))]
    fp={};gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    def fingerprint(row):
        s=spectra.loc[row,'normalized_smiles']
        if s not in fp:fp[s]=gen.GetFingerprint(Chem.MolFromSmiles(s))
        return fp[s]
    pairs=[]
    for g in read(HERE/'replicate_groups.json'):
        if g['ingest_lib']!='enveda-180':continue
        for ori in (0,1):
            for qi,q in enumerate(g['rows']):
                pos=sc(q[ori],q[1-ori])
                for ni,r in enumerate(g['rows']):
                    if ni==qi:continue
                    neg=sc(q[ori],r[1-ori]);tan=DataStructs.TanimotoSimilarity(fingerprint(q[ori]),fingerprint(r[1-ori]))
                    category='muy alta (>=0.85)' if tan>=.85 else 'alta (0.65-0.85)' if tan>=.65 else 'media (0.35-0.65)' if tan>=.35 else 'baja (<0.35)'
                    pairs.append(dict(formula=g['molecular_formula'],key=g['keys'][qi],rival=g['keys'][ni],category=category,tanimoto=tan,
                         win_sqrt=float(pos[0]>neg[0]+1e-12)+.5*float(abs(pos[0]-neg[0])<=1e-12),
                         win_dice=float(pos[2]>neg[2]+1e-12)+.5*float(abs(pos[2]-neg[2])<=1e-12),
                         win_linear=float(pos[1]>neg[1]+1e-12)+.5*float(abs(pos[1]-neg[1])<=1e-12)))
    pf=pd.DataFrame(pairs);pf.to_parquet(OUT/'enveda_pairwise_difficulty.parquet',index=False);strata=[]
    for category,g in pf.groupby('category'):
        strata.append(dict(category=category,directed_comparisons=len(g),identities=g.key.nunique(),formulas=g.formula.nunique(),
                      sqrt_win=ci(g.groupby('formula').win_sqrt.mean()),dice_win=ci(g.groupby('formula').win_dice.mean()),
                      linear_win=ci(g.groupby('formula').win_linear.mean())))
    energy=[]
    for p in read(OUT/'multiview_pools.json'):
        if p['experiment']!='energies_20_40_60':continue
        for ori in (0,1):
            cube=np.array([[[sc(q[ori],r[1-ori])[0] for r in rows] for q in rows] for rows in p['rows']])
            for qi,key in enumerate(p['keys']):
                base=ranking_metrics(cube[1,qi],qi)
                for vi,ce in enumerate((20,40,60)):
                    met=ranking_metrics(cube[vi,qi],qi)
                    energy.append(dict(source=p['source'],formula=p['formula'],key=key,energy=ce,paired_auc=met[0],top1=met[1],delta_vs40=met[0]-base[0]))
    ef=pd.DataFrame(energy);ef.to_parquet(OUT/'matched_single_energy_queries.parquet',index=False);en=[]
    for (source,ce),g in ef.groupby(['source','energy']):
        en.append(dict(source=source,energy=int(ce),formulas=g.formula.nunique(),auc=ci(g.groupby('formula').paired_auc.mean()),delta_vs40=ci(g.groupby('formula').delta_vs40.mean())))
    original=pd.read_parquet(OUT/'broad_pair_scores.parquet');broad=read(HERE/'broad_pairs.json');oo=[]
    for p in broad:oo.append([ex(a,b) for a,b in zip(p['rows_a'],p['rows_b'])])
    vv=np.array(oo);exact_all=(vv>=.95).all(1);old_all=original.sqrt_all_ge095.to_numpy()
    rep=dict(status='DESCRIPTIVE_DIFFICULTY_ANALYSIS',enveda_structural_strata=strata,matched_energy_contrasts=en,
             broad_optimal_sensitivity=dict(pairs=len(vv),all_three_ge095_original=int(old_all.sum()),all_three_ge095_optimal=int(exact_all.sum()),
                   changed_classifications=int((old_all!=exact_all).sum()),fraction_all_three_optimal=float(exact_all.mean()),
                   ge095_by_energy={str(ce):int((vv[:,i]>=.95).sum()) for i,ce in enumerate((20,40,60))}),
             note='Structural strata descriptive, energy contrasts prespecified; no chosen inference weights or Kaggle model.')
    (OUT/'hard_case_analysis.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(rep,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
