import json
import pandas as pd
R = r'C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501'
c = pd.read_parquet(R + '/cache/candidates.parquet')
for col in ['np_status','is_np','spectral_flag','annotation_table','pop_bin','in_public_extlib_snapshot','extlib_key_absent_in_resolved_rows']:
    print(col, c[col].astype(str).value_counts(dropna=False).to_dict())
a = json.load(open(R + '/cache/r10_annotated.json', encoding='utf-8'))
print(type(a), len(a))
if isinstance(a, list):
    print(json.dumps(a[0])[:1500]); print(sorted(a[0].keys()))
elif isinstance(a, dict):
    k = list(a.keys())[:5]; print(k); print(json.dumps(a[k[0]])[:1500])
lab = pd.DataFrame(json.load(open(R + '/panel/labels/all_labels.json', encoding='utf-8')))
print(lab.np_status.value_counts().to_dict(), lab.cohort.value_counts().to_dict(), lab.annotation_table.astype(str).value_counts(dropna=False).to_dict())
print('keys in candidates', lab.key.isin(set(c.key)).groupby(lab.cohort).sum().to_dict())
print(lab.groupby(['cohort','np_status']).size())
