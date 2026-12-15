"""Censo 2 para la compuerta B0 (solo lectura, CPU, un hilo): parecido de la quimica de enveda-180 con la libreria simulada.

El censo 1 mostro que la libreria es casi toda COCONUT sin espectro (src 2 de pool_meta: 352.428 de 354.938) y que el
NP_Score no separa a los 34 productos naturales limpios (mediana -1,39, como el resto de enveda-180). Este censo mide,
en una muestra de 5.000 moleculas solo enveda-180 con [M+H]+, el mejor Tanimoto con las estructuras de la libreria que
tienen espectro simulado, para definir los paneles por cercania a la libreria y no por NP_Score. No mira modelos.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
LIB = ROOT / 'datasets' / 'casmi26-parent-sim'
OUT = HERE / 'results' / 'census2.json'
HPLUS, SEED, N_SAMPLE = '[M+H]+', 20261207, 5000
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.1f}s] {msg}', flush=True)


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else GEN.GetFingerprint(m)


def scaffold(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def main():
    meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet', columns=['adduct', 'sid', 'lib'])
    ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet', columns=['inchikey14', 'smiles', 'sid'])
    libs = meta.groupby('sid').lib.agg(lambda v: frozenset(int(x) for x in v))
    only0 = set(libs[libs.apply(lambda s: s == frozenset([0]))].index.tolist())
    has_h = set(meta.sid.values[(meta.adduct.values == HPLUS) & (meta.lib.values == 0)].tolist())
    cand = np.array(sorted(s for s in only0 if s in has_h))
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(cand, size=N_SAMPLE, replace=False))
    log(f'solo enveda-180 con [M+H]+: {len(cand)}; muestra {len(sample)}')

    par = pd.read_parquet(LIB / 'parents.parquet', columns=['key', 'con_consenso'])
    lib_smiles = json.loads((LIB / 'par_smiles.json').read_text(encoding='utf-8'))
    assert len(lib_smiles) == len(par)
    keep = np.flatnonzero(par.con_consenso.values)
    lib_fps = [f for f in (fp(lib_smiles[i]) for i in keep) if f is not None]
    log(f'huellas de la libreria con consenso: {len(lib_fps)}')

    smiles = ts.smiles.values
    best = np.zeros(len(sample))
    n07 = np.zeros(len(sample), dtype=int)
    for i, s in enumerate(sample):
        f = fp(smiles[s])
        if f is None:
            best[i] = np.nan
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, lib_fps))
        best[i] = sims.max()
        n07[i] = int((sims >= 0.7).sum())
        if i and i % 1000 == 0:
            log(f'{i}/{len(sample)}')
    bins = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
    hist = pd.cut(pd.Series(best), bins, right=False).value_counts().sort_index()
    out = dict(
        solo_enveda180_con_MH=int(len(cand)), muestra=int(len(sample)), semilla=SEED,
        mejor_tanimoto_cuartiles=[float(x) for x in np.nanpercentile(best, [0, 10, 25, 50, 75, 90, 100])],
        histograma={str(k): int(v) for k, v in hist.items()},
        fraccion_con_vecino_ge07=float(np.mean(n07 > 0)))
    log(f"mejor Tanimoto: {out['mejor_tanimoto_cuartiles']}; histograma {out['histograma']}")

    # Tamano de los grupos de andamio en train: cuantas estructuras se irian a la reserva por cada molecula de la muestra
    sc_train = pd.Series([scaffold(s) for s in smiles])
    counts = sc_train.value_counts()
    sc_sample = sc_train.values[sample]
    grp = np.array([counts.get(x, 0) if x not in (None, '') else -1 for x in sc_sample])
    out['andamio'] = dict(
        sin_anillos=int((grp == -1).sum()),
        tamano_grupo_cuartiles=[float(x) for x in np.percentile(grp[grp > 0], [0, 25, 50, 75, 90, 99, 100])],
        mayores_andamios_train=[[str(k), int(v)] for k, v in counts.head(5).items()])
    log(f"andamios: {out['andamio']}")
    out['segundos'] = round(time.time() - T0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    log(f'escrito {OUT}')


if __name__ == '__main__':
    main()
