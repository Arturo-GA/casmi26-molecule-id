"""Check that every downloaded replay file opens (csv / json / parquet / pkl) before the pod is deleted."""
import json, pickle
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parent / 'out'
bad, n, tot = [], 0, 0
for p in sorted(R.rglob('*')):
    if not p.is_file():
        continue
    n += 1; tot += p.stat().st_size
    try:
        if p.suffix == '.csv':
            pd.read_csv(p, nrows=5)
        elif p.suffix == '.json':
            json.loads(p.read_bytes())
        elif p.suffix == '.parquet':
            pd.read_parquet(p)
        elif p.suffix == '.pkl':
            pickle.loads(p.read_bytes())
    except Exception as e:  # noqa: BLE001
        bad.append((str(p.relative_to(R)), repr(e)[:120]))
for d in ('w_base', 'w_novt', 'w_nostrat'):
    s = pd.read_csv(R / d / 'submission_arm1.csv')
    print(d, 'submission_arm1 rows', len(s))
print('files', n, 'bytes', tot, 'bad', bad)
