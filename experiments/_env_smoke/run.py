"""Prueba minima del entorno local: librerias, datos y contrato del lanzador. Segundos, CPU."""
import json, os, random
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem, rdBase
from rdkit.Chem import inchi

SEED = int(os.environ.get('CASMI_SEED', '0'))
PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
random.seed(SEED); np.random.seed(SEED)


@njit(cache=False)
def dot(a, b):
    s = 0.0
    for i in range(a.size):
        s += a[i] * b[i]
    return s


rows = int(PARAMS.get('rows', 256))
pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
batch = next(pf.iter_batches(batch_size=rows, columns=['normalized_smiles', 'inchikey14', 'precursor_mz']))
smiles = batch.column('normalized_smiles').to_pylist()
keys = batch.column('inchikey14').to_pylist()
match = sum(inchi.MolToInchiKey(Chem.MolFromSmiles(s))[:14] == k for s, k in zip(smiles, keys))
x = np.random.rand(1000)

metrics = {
    'rdkit_version': rdBase.rdkitVersion,
    'rdkit_matches_scorer_pin': rdBase.rdkitVersion == '2026.03.3',
    'train_rows_total': pf.metadata.num_rows,
    'train_columns': pf.metadata.num_columns,
    'rows_read': len(smiles),
    'inchikey14_match': match,
    'numba_dot_ok': bool(abs(dot(x, x) - float(x @ x)) < 1e-9),
    'seed': SEED,
    'seeded_draw': float(x[0]),
}
(RUN_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
print(json.dumps(metrics, indent=2))
assert metrics['numba_dot_ok'] and metrics['rdkit_matches_scorer_pin']
