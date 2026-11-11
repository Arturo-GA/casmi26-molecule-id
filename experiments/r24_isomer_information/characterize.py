"""Descriptive structural strata and examples; no model/threshold selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE))
from evaluate import ci
def read(p):return json.loads(p.read_text())
PATTERNS={'amida':'[CX3](=[OX1])[NX3]','ester':'[CX3](=[OX1])[OX2][#6]','acido':'[CX3](=[OX1])[OX2H1]',
          'fenol':'[OX2H1]-[c]','alcohol':'[OX2H1]-[CX4]','nitrilo':'[CX2]#N',
          'sulfonilo':'S(=O)(=O)','fosforo':'[P]','halogeno':'[F,Cl,Br,I]'}
def main():
    start=time.monotonic();spectra=pd.read_parquet(HERE/'spectra_selected.parquet',columns=['row_id','metric_key','normalized_smiles','molecular_formula','precursor_mz','precursor_fraction'])
    rows=spectra.set_index('row_id');broad=read(HERE/'broad_pairs.json');rep=read(HERE/'replicate_groups.json')
    need={r for p in broad for r in (p['rows_a'][0],p['rows_b'][0])}
    need.update(r for g in rep for rs in g['rows'] for r in rs)
    smiles={str(rows.loc[r,'normalized_smiles']) for r in need}
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    patterns={k:Chem.MolFromSmarts(v) for k,v in PATTERNS.items()};features={};failures=[]
    for smi in sorted(smiles):
        mol=Chem.MolFromSmiles(smi)
        if mol is None:failures.append(smi);continue
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        vector=tuple(len(mol.GetSubstructMatches(p)) for p in patterns.values())
        features[smi]=dict(fp=generator.GetFingerprint(mol),scaffold=scaffold,functions=vector,
              formula=rdMolDescriptors.CalcMolFormula(mol),rare=any(a.GetSymbol() in ['B','P','Si','Se','I'] for a in mol.GetAtoms()),
              aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(mol),rings=rdMolDescriptors.CalcNumRings(mol))
    results=pd.read_parquet(OUT/'broad_pair_scores.parquet');extra=[]
    for p in broad:
        sa=str(rows.loc[p['rows_a'][0],'normalized_smiles']);sb=str(rows.loc[p['rows_b'][0],'normalized_smiles']);a=features[sa];b=features[sb]
        tan=float(DataStructs.TanimotoSimilarity(a['fp'],b['fp']))
        extra.append(dict(formula=p['formula'],key_a=p['key_a'],key_b=p['key_b'],smiles_a=sa,smiles_b=sb,tanimoto=tan,
          structural_similarity='muy alta (>=0.85)' if tan>=.85 else 'alta (0.65-0.85)' if tan>=.65 else 'media (0.35-0.65)' if tan>=.35 else 'baja (<0.35)',
          scaffold_relation='ambas aciclicas' if not a['scaffold'] and not b['scaffold'] else 'mismo esqueleto de anillos' if a['scaffold']==b['scaffold'] else 'distinto esqueleto de anillos',
          functional_difference=a['functions']!=b['functions'],rare_element=a['rare'] or b['rare'],
          rdkit_formula_agrees=a['formula']==b['formula']==p['formula']))
    described=results.merge(pd.DataFrame(extra),on=['formula','key_a','key_b'],validate='one_to_one')
    described.to_parquet(OUT/'broad_structural_strata.parquet',index=False)
    strata=[]
    for column in ['structural_similarity','scaffold_relation','functional_difference','rare_element']:
        for value,g in described.groupby(column):
            strata.append(dict(axis=column,group=str(value),pairs=len(g),formulas=g.formula.nunique(),
                 all_three_high_similarity=int(g.sqrt_all_ge095.sum()),fraction_all_three=float(g.sqrt_all_ge095.mean()),
                 fraction_any=float(g.sqrt_any_ge095.mean()),median_mean_similarity=float(g.sqrt_mean.median()),
                 fraction_all_three_formula_macro=ci(g.groupby('formula').sqrt_all_ge095.mean())))
    # Paired comparison of all fixed scorers with the preregistered primary.
    single=pd.read_parquet(OUT/'single_view_queries.parquet');contrasts=[]
    for source,g in single.groupby('source'):
        wide=g.pivot(index=['formula','group_id','orientation','key'],columns='method',values='paired_auc')
        for method in wide.columns:
            if method=='sqrt_cosine':continue
            d=(wide[method]-wide.sqrt_cosine).groupby(level='formula').mean()
            contrasts.append(dict(source=source,method=method,delta_vs_sqrt=ci(d.values)))
    # Three outcome categories, first deterministic cases only, for explanation.
    multi=pd.read_parquet(OUT/'multiview_queries.parquet');m=multi[(multi.source=='enveda-180')&(multi.experiment=='energies_20_40_60')&(multi.method=='sqrt_cosine')]
    pools={p['id']:p for p in read(OUT/'multiview_pools.json')}
    examples=[];seen=set()
    for label,cond in [('rescata_con_energias',m.corrected),('dana_al_promediar',m.damaged),('sigue_ambiguo',(m.base_top1==0)&(m.multi_top1==0)),('ya_distinguible',(m.base_top1==1)&(m.multi_top1==1))]:
        candidates=m[cond].sort_values(['group_id','key','orientation'])
        count=0
        for r in candidates.itertuples():
            if (r.group_id,r.key) in seen:continue
            seen.add((r.group_id,r.key));p=pools[r.group_id];qi=p['keys'].index(r.key)
            examples.append(dict(category=label,group_id=r.group_id,formula=r.formula,key=r.key,orientation=int(r.orientation),
                  pool=p,query_index=qi,base_top1=float(r.base_top1),multi_top1=float(r.multi_top1),
                  truth_smiles=str(rows.loc[p['rows'][0][qi][0],'normalized_smiles'])))
            count+=1
            if count==2:break
    report=dict(status='DESCRIPTIVE_POSTEVALUATION_STRATA',seconds=time.monotonic()-start,structures=len(smiles),rdkit_failures=len(failures),
      broad_formula_mismatch_pairs=int((~described.rdkit_formula_agrees).sum()),strata=strata,paired_fixed_method_contrasts=contrasts,
      examples=examples,limitations='Strata and examples are descriptive; labels known, no new held-out test, no change of thresholds or models.')
    (OUT/'structural_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('examples','paired_fixed_method_contrasts')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
