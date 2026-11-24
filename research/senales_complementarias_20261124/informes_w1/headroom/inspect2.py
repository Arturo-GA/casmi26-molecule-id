import json, sys
import pandas as pd
R = r'C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501'
t = pd.read_parquet(R + '/panel/batches/batch_000/test.parquet')
print(t.shape)
print(t.dtypes.to_string())
for c in t.columns:
    if t[c].dtype == object or str(t[c].dtype).startswith('str') or str(t[c].dtype)=='string':
        try:
            vc = t[c].astype(str).value_counts()
            if len(vc) < 40:
                print(c, vc.to_dict())
            else:
                print(c, 'nunique', len(vc), list(vc.index[:3]))
        except Exception as e:
            print(c, 'err', e)
    else:
        try:
            print(c, t[c].describe().to_dict())
        except Exception as e:
            print(c, 'err', e)
print(t.head(2).T.to_string()[:3000])
print(open(R + '/panel/batches/batch_000/input_manifest.json').read())
