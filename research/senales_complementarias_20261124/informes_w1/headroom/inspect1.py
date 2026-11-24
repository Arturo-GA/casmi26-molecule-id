import json, sys
import pandas as pd
R = r'C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501'
O = R + '/outputs/raw0501_runpod_l40s_fp16_empty_pool_v2'
lab = json.load(open(R + '/panel/labels/all_labels.json', encoding='utf-8'))
print(type(lab), len(lab))
if isinstance(lab, list):
    print(json.dumps(lab[0], indent=1)[:3000])
    print(sorted(lab[0].keys()))
elif isinstance(lab, dict):
    print(list(lab.keys())[:10])
ev = pd.read_parquet(O + '/final_candidate_evidence.parquet')
print(ev.shape)
print(ev.dtypes.to_string())
print(ev.head(3).T.to_string()[:4000])
nf = pd.read_parquet(O + '/neural_candidate_features.parquet')
print(nf.shape)
print(nf.dtypes.to_string())
print(nf.head(2).T.to_string()[:3000])
