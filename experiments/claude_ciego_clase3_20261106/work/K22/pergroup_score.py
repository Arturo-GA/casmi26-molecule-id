import sys, json, time, copy
from pathlib import Path
import pandas as pd
TOOLS = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
sys.path.insert(0, str(TOOLS))
import casetools as ct
pk = ct.load('K22')
groups = {'v1': ['1'], 'v10': ['10'], 'nh4': ['2','3','4','5','6','7','8','9','11','12']}
inp = sys.argv[1]; out = sys.argv[2]
if inp.endswith('.csv'):
    df = pd.read_csv(inp)
    smiles = df['SMILES'].tolist() if 'SMILES' in df.columns else df['smiles'].tolist()
else:
    smiles = [l.strip().split(',')[0] for l in open(inp, encoding='utf-8') if l.strip()]
res = {'smiles': smiles}
for g, vs in groups.items():
    t = time.time()
    p2 = dict(pk); p2['spectra'] = [s for s in pk['spectra'] if str(s['view']) in vs]
    rows = ct.score_smiles(p2, smiles)
    res[g] = [r.get('frag', -1) if r.get('valid') else -1 for r in rows]
    res['key'] = [r.get('key') if r.get('valid') else None for r in rows]
    print(g, 'done', round(time.time()-t,1), 's', file=sys.stderr)
pd.DataFrame(res).to_csv(out, index=False)
