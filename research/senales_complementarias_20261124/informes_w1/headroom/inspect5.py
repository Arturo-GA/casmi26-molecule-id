import pandas as pd, numpy as np, pyarrow.parquet as pq
D = r'C:/Kaggle/CASMI 2026/'
e = pq.read_schema(D + 'research/external/extlib_gnps_full/ext_meta.parquet'); print(e)
t = pd.read_parquet(D + 'research/external/extlib_gnps_full/ext_meta.parquet')
print(t.shape); print(t.head(2).T.to_string()[:1500])
p = pd.read_parquet(D + 'research/external/np_panel_benchmark/panel_difficulty.parquet')
print(p.shape); print(list(p.columns))
for c in ['np_class','np_pathway','np_superclass']:
    if c in p.columns: print(c, p[c].astype(str).value_counts().head(15).to_dict())
O = D + 'experiments/r10b_external_np_0501/outputs/raw0501_runpod_l40s_fp16_empty_pool_v2/'
ev = pd.read_parquet(O + 'final_candidate_evidence.parquet')
known = set(zip(ev.molecule_id, ev.smiles))
allsmi = set(ev.smiles)
for f in ['submission_pre_apex_extlib.csv','submission_pre_aprior.csv','submission_pre_npx.csv','submission_pre_e180x.csv','submission_pre_n035net.csv','submission.csv']:
    s = pd.read_csv(O + f, dtype=str, keep_default_na=False)
    smis = set(x for v in s.smiles for x in v.split(';') if x)
    print(f, len(s), 'unique smiles', len(smis), 'not in final evidence', len(smis - allsmi))
print('evidence per-molecule library_max nan count', ev.groupby('molecule_id').library_max.max().isna().sum(), 'evidence_available false mols', (~ev.groupby('molecule_id').evidence_available.any()).sum())
print(ev.groupby('molecule_id').library_max.max().describe())
