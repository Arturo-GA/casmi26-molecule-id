"""Diagnose Engine2 coverage using spectra and catalogue masses, never query answers."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import ast
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
RDLogger.DisableLog('rdApp.*')
start = time.monotonic()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

# Extract only the exact frozen adduct arithmetic, without importing the engine.
source = (HERE/'engine2/pv.py').read_text(encoding='utf-8')
nodes = ast.parse(source).body
keep = {'MASS', 'E', 'PROTON', 'H2O', 'NH4', 'FORMATE', 'ACETATE', 'ADDUCTS'}
selected = [n for n in nodes if isinstance(n, ast.Assign) and
            any(isinstance(t, ast.Name) and t.id in keep for t in n.targets)]
selected += [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == 'neutral_mass']
ns = {'np': np}
exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), 'frozen_adducts', 'exec'), ns)
queries = pd.read_parquet(EXP/'upload/queries.parquet')
engine = json.loads((EXP/'failure_v2_output/eng_lists.json').read_text())
missing = sorted(set(queries.molecule_id.astype(str))-set(engine))
assert missing and not any(not v['smiles'] for v in engine.values())
tables = {}
pins = {'queries': sha(EXP/'upload/queries.parquet'), 'engine2_source': sha(HERE/'engine2/casmi_engine.py'),
        'eng_lists': sha(EXP/'failure_v2_output/eng_lists.json')}
for p in (HERE/'mass_catalogues').glob('*.npy'):
    a = np.load(p); tables[p.name] = np.sort(a[np.isfinite(a)].astype(float)); pins[p.name] = sha(p)
cache = HERE/'mass_catalogues/training_exact_masses.npy'
if not cache.exists():
    tr = pd.read_parquet(ROOT/'data/train.parquet', columns=['inchikey14', 'normalized_smiles']).dropna().drop_duplicates('inchikey14')
    masses = []
    for i, s in enumerate(tr.normalized_smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            try: masses.append(float(ExactMolWt(mol)))
            except Exception: pass
        if i % 25000 == 0: print('TRAIN MASS AUDIT', i, '/', len(tr), round(time.monotonic()-start, 1), flush=True)
    np.save(cache, np.sort(np.array(masses)))
tables[cache.name] = np.load(cache); pins[cache.name] = sha(cache)
rows = []
for mid, sub in queries.groupby('molecule_id', sort=True):
    masses = ns['neutral_mass'](sub.precursor_mz.to_numpy(dtype=float), sub.adduct.to_numpy(dtype=str))
    masses = masses[np.isfinite(masses)]
    target = float(np.median(masses)) if len(masses) else None
    counts = {}
    for name, a in tables.items():
        counts[name] = {str(ppm): int(np.searchsorted(a, target*(1+ppm/1e6), side='right') - np.searchsorted(a, target*(1-ppm/1e6)))
                        for ppm in (10,30)} if target is not None else {'10':0,'30':0}
    rows.append(dict(molecule_id=str(mid), target=target, counts=counts, engine2_present=str(mid) in engine,
                     adducts=list(map(str, sub.adduct)), instrument_types=list(map(str, sub.instrument_type)),
                     peaks=[len(x) for x in sub.ms2_mzs]))
expected = [r['molecule_id'] for r in rows if r['target'] is None or not any(x['30'] for x in r['counts'].values())]
assert missing == expected, (missing, expected)
report = dict(status='PASS_EXPLAINED_ZERO_CANDIDATES', missing_ids=missing, expected_absent_ids=expected,
              engine2_covered=len(engine), queries=len(rows), missing_rows=[r for r in rows if r['molecule_id'] in missing],
              all_query_mass_counts=rows, hashes=pins, query_answers_read=False,
              note='Mass union is a superset of deduplicated/fingerprintable Engine2 candidates; zero in this superset proves zero in the real pool.',
              seconds=time.monotonic()-start)
(HERE/'engine2_coverage_audit.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('all_query_mass_counts','hashes')}, indent=2), flush=True)
