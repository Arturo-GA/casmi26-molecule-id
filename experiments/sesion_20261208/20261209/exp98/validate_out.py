"""EXP98: validate a kernel's submission.csv and compare with a reference submission (lists / first places)."""
import json, sys
from pathlib import Path
import pandas as pd

new, ref = Path(sys.argv[1]), Path(sys.argv[2])
A = pd.read_csv(new, dtype=str, keep_default_na=False)
B = pd.read_csv(ref, dtype=str, keep_default_na=False)
res = dict(columns=A.columns.tolist(), rows=len(A), ids_unique=bool(A.molecule_id.is_unique),
           empty_smiles=int((A.smiles == '').sum()), null=int(A.isna().sum().sum()))
n = A.smiles.str.split(';').map(lambda x: len([s for s in x if s]))
res['max_candidates'], res['min_candidates'] = int(n.max()), int(n.min())
res['same_ids_as_ref'] = set(A.molecule_id) == set(B.molecule_id)
m = A.merge(B, on='molecule_id', suffixes=('', '_ref'))
res['lists_differ'] = int((m.smiles != m.smiles_ref).sum())
res['first_changed'] = int((m.smiles.str.split(';').str[0] != m.smiles_ref.str.split(';').str[0]).sum())
res['valid'] = (res['columns'] == ['molecule_id', 'smiles'] and res['ids_unique'] and res['null'] == 0
                and res['max_candidates'] <= 25 and res['same_ids_as_ref'])
print(json.dumps(res, indent=1))
