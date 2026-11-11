"""Pregunta registrada antes de mirar: de las respuestas que el 0.479 deja fuera de sus 25 finales,
cuantas siguen dentro del contexto de candidatas exportado por R10 (BASE u PREFUSION u ENG u PC,
mediana 76 por molecula), y la perdida es de FORMULA (su formula no esta entre las 25) o de ORDEN
entre isomeros (su formula si esta, pero ella no)?

Solo lectura sobre exportaciones existentes de R10. Identidad = clave de la metrica (tools/metric_key).
usage: python -I pool_depth.py
"""
import os, sys, json, time, collections
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_n] = '1'
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
R10 = ROOT / 'experiments/r10_r8_confirmation_0479_gpu/output'
sys.path.insert(0, str(ROOT / 'tools'))
from metric_key import metric_key
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

t0 = time.time()
labels = json.loads((R10 / 'r10_payload/labels.json').read_text(encoding='utf8'))
pools = json.loads((R10 / 'r10_candidate_context.json').read_text(encoding='utf8'))
final = pd.read_csv(R10 / 'r10_baseline_0479.csv', dtype=str, keep_default_na=False)
final_lists = {r.molecule_id: r.smiles.split(';') for r in final.itertuples(index=False)}
print('moleculas', len(labels), 'listas finales', len(final_lists), flush=True)

KEY = {}
def key_of(smi):
    if smi not in KEY:
        KEY[smi] = metric_key(smi)
    return KEY[smi]

FORM = {}
def formula_of(smi):
    if smi not in FORM:
        m = Chem.MolFromSmiles(smi)
        FORM[smi] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    return FORM[smi]

rows = []
for i, lab in enumerate(labels):
    mid = lab['molecule_id']; truth = lab['key']; pool = pools.get(mid, []); top25 = final_lists[mid]
    k25 = [key_of(s) for s in top25]
    rank25 = (k25.index(truth) + 1) if truth in k25 else 0
    kpool = [key_of(s) for s in pool]
    rank_pool = (kpool.index(truth) + 1) if truth in kpool else 0
    rows.append(dict(molecule_id=mid, split=lab['split'], truth=truth, formula=lab['formula'],
                     n_pool=len(pool), n25=len(top25), rank25=rank25, rank_pool=rank_pool))
    if (i + 1) % 128 == 0:
        print('  keyed', i + 1, round(time.time() - t0, 1), 's', flush=True)
d = pd.DataFrame(rows)
print('claves calculadas:', len(KEY), 'en', round(time.time() - t0, 1), 's', flush=True)

out = {}
for split in ('confirmation', 'calibration', 'all'):
    s = d if split == 'all' else d[d.split == split]
    n = len(s)
    in25 = (s.rank25 > 0).sum(); inpool = (s.rank_pool > 0).sum()
    extra = ((s.rank25 == 0) & (s.rank_pool > 0)).sum()
    mrr25 = np.where(s.rank25 > 0, 1.0 / s.rank25.clip(lower=1), 0.0).mean()
    oracle_pool = (s.rank_pool > 0).mean()  # selector perfecto: respuesta a rango 1
    out[split] = dict(n=int(n), recall25=int(in25), recall_pool=int(inpool),
                      recuperables_extra=int(extra), recall25_pct=round(100 * in25 / n, 1),
                      recall_pool_pct=round(100 * inpool / n, 1), mrr25_base=round(float(mrr25), 4),
                      techo_oraculo_sobre_pool=round(float(oracle_pool), 4),
                      pool_median=int(s.n_pool.median()), pool_max=int(s.n_pool.max()))
print(json.dumps(out, indent=1), flush=True)

# De las recuperables extra: la formula esta entre las 25 (perdida de orden) o no (perdida de formula)?
sub = d[(d.rank25 == 0) & (d.rank_pool > 0)]
diag = collections.Counter(); pos = []
for r in sub.itertuples(index=False):
    top25 = final_lists[r.molecule_id]
    f25 = {formula_of(s) for s in top25}
    diag['formula_presente_en_25' if r.formula in f25 else 'formula_ausente_de_25'] += 1
    pos.append(r.rank_pool)
print('recuperables extra:', len(sub), dict(diag), flush=True)
if pos:
    print('posicion en el pool: p50', int(np.median(pos)), 'p90', int(np.percentile(pos, 90)), 'max', max(pos), flush=True)

# Y de las que la base NO tiene en ningun sitio: cuantas tienen su formula en el pool?
miss = d[d.rank_pool == 0]
fm = collections.Counter()
for r in miss.itertuples(index=False):
    fpool = {formula_of(s) for s in pools.get(r.molecule_id, [])}
    fm['formula_en_pool' if r.formula in fpool else 'formula_fuera_del_pool'] += 1
print('sin respuesta en el pool:', len(miss), dict(fm), flush=True)

# Composicion de formulas: cuantas formulas distintas hay en las 25 y en el pool
nf25 = []; nfp = []
for r in d.itertuples(index=False):
    nf25.append(len({formula_of(s) for s in final_lists[r.molecule_id]}))
    nfp.append(len({formula_of(s) for s in pools.get(r.molecule_id, [])}))
print('formulas distintas en las 25: p50', int(np.median(nf25)), '| en el pool: p50', int(np.median(nfp)), flush=True)
d.to_csv(OUT / 'pool_depth_per_molecule.csv', index=False)
(OUT / 'pool_depth.json').write_text(json.dumps(dict(
    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), splits=out, recuperables=dict(diag),
    sin_respuesta_en_pool=dict(fm), formulas_25_p50=int(np.median(nf25)), formulas_pool_p50=int(np.median(nfp)),
    posicion_en_pool=dict(p50=int(np.median(pos)) if pos else None, max=max(pos) if pos else None),
    seconds=round(time.time() - t0, 1)), indent=1), encoding='utf8')
print('listo en', round(time.time() - t0, 1), 's')
