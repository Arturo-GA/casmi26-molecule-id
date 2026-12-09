"""Make an exported CSV (export_fgn.py) schema-complete for FraGNNet step 2: add every stage-1 column (01_prepare_df.MSP_KEY_DICT values)
that we do not produce as NaN, notes = '', and ramped/stepped/normalized = False. Optional random subsample.
Run with the fgn env.  usage: finalize_df.py <in.csv> <out_dir> <dset_name> [n_sample=0] [seed=0]"""
import importlib.util, sys
import numpy as np, pandas as pd

R = '/root/autodl-tmp/fgn/ext/fragnnet'
spec = importlib.util.spec_from_file_location('prep01', f'{R}/preproc_scripts/01_prepare_df.py'); P1 = importlib.util.module_from_spec(spec)
sys.argv_saved = sys.argv; spec.loader.exec_module(P1)
src, out, name = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 0; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
d = pd.read_csv(src, keep_default_na=False, na_values=[''])
if n and n < len(d): d = d.sample(n, random_state=seed).sort_values('spec_id')
d['spec_id'] = np.arange(len(d))
for v in P1.MSP_KEY_DICT.values():
    if v not in d.columns: d[v] = np.nan
d['notes'] = ''
for c in ('ramped', 'stepped', 'normalized'): d[c] = False
d.to_csv(f'{out}/{name}_df.csv', index=False)
print(name, len(d), 'columns', len(d.columns), 'dsets', d.dset.value_counts().head(5).to_dict())
