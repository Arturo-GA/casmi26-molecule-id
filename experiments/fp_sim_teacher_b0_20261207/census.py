"""Censo de datos para disenar la compuerta B0 de la linea B (solo lectura, CPU, un hilo).

No entrena modelos ni mira resultados de ninguno: solo cuenta espectros, paneles posibles, vecinos en la libreria
simulada de la linea A y andamios compartidos con train. Sirve para fijar el protocolo antes de gastar nada.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
LIB = ROOT / 'datasets' / 'casmi26-parent-sim'
P2 = ROOT / 'experiments' / 'parent_anchor_e2e_20261206' / 'p2_queries.parquet'
OUT = HERE / 'results' / 'census.json'
HPLUS = '[M+H]+'
SEED = 20261207
T0 = time.time()
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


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


def neighbor_counts(q_fps, lib_fps):
    """Por consulta: vecinos de la libreria con Tanimoto >= 0,7 y >= 0,5; y la union de los >= 0,7."""
    n7, n5, union7, best = [], [], set(), []
    for f in q_fps:
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(f, lib_fps))
        idx7 = np.flatnonzero(s >= 0.7)
        n7.append(int(idx7.size))
        n5.append(int((s >= 0.5).sum()))
        best.append(float(s.max()) if s.size else 0.0)
        union7.update(idx7.tolist())
    q = lambda v: [float(x) for x in np.percentile(v, [0, 25, 50, 75, 100])] if len(v) else []
    return dict(n=len(q_fps), ge07_cuartiles=q(n7), ge05_cuartiles=q(n5), mejor_tanimoto_cuartiles=q(best),
                con_algun_vecino_ge07=int(sum(x > 0 for x in n7)), union_ge07=len(union7))


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = {}

    # 1) Espectros reales de train
    meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet',
                           columns=['adduct', 'sid', 'lib', 'instr', 'mode', 'collision_energy_orig_units'])
    out['espectros_total'] = int(len(meta))
    g = meta.groupby(['lib', 'instr', 'mode']).agg(espectros=('sid', 'size'), estructuras=('sid', 'nunique'))
    out['por_lib_instr_modo'] = [dict(lib=int(a), instr=int(b), modo=int(c), **{k: int(v) for k, v in r.items()})
                                 for (a, b, c), r in g.iterrows()]
    out['aductos_lib0_top'] = {str(k): int(v) for k, v in meta.adduct[meta.lib == 0].value_counts().head(8).items()}
    log(f"espectros {len(meta)}; lib x instr x modo: {len(g)} grupos")

    ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet', columns=['inchikey14', 'smiles', 'formula', 'mass', 'sid'])
    keys, smiles, masses = ts.inchikey14.values, ts.smiles.values, ts.mass.values.astype(float)
    libs = meta.groupby('sid').lib.agg(lambda v: frozenset(int(x) for x in v))
    only0 = set(libs[libs.apply(lambda s: s == frozenset([0]))].index.tolist())
    has_h = set(meta.sid.values[(meta.adduct.values == HPLUS) & (meta.lib.values == 0)].tolist())
    cand = sorted(s for s in only0 if s in has_h)
    out['estructuras_train'] = int(len(ts))
    out['solo_enveda180'] = len(only0)
    out['solo_enveda180_con_MH'] = len(cand)
    log(f"estructuras de train {len(ts)}; solo enveda-180 {len(only0)}; con [M+H]+ {len(cand)}")

    # 2) Panel limpio de productos naturales (34) y pertenencia a las bases NP del pool
    P = pd.read_parquet(SB / 'aux' / 'pool_meta.parquet', columns=['key', 'smiles', 'src'])
    np_keys = set(P.key.values[P.src.values == 3].tolist())
    p34 = pd.read_parquet(P2)
    rebuilt = sorted(s for s in cand if keys[s] in np_keys)
    out['panel34'] = dict(n=int(len(p34)), reconstruido=len(rebuilt),
                          igual=bool(sorted(p34.query_sid.tolist()) == rebuilt))
    log(f"panel limpio: {len(p34)} (reconstruido {len(rebuilt)}, igual={out['panel34']['igual']})")

    # 3) Parecido a producto natural (NP_Score de RDKit) entre las solo enveda-180 con [M+H]+
    fscore = npscorer.readNPModel()
    nps = np.full(len(cand), np.nan)
    for i, s in enumerate(cand):
        m = Chem.MolFromSmiles(smiles[s])
        if m is not None:
            nps[i] = npscorer.scoreMol(m, fscore)
        if i and i % 40000 == 0:
            log(f"NP_Score {i}/{len(cand)}")
    candm = masses[cand]
    p34_nps = nps[np.isin(cand, p34.query_sid.values)]
    out['np_score'] = dict(
        cuartiles_todas=[float(x) for x in np.nanpercentile(nps, [0, 25, 50, 75, 100])],
        cuartiles_panel34=[float(x) for x in np.nanpercentile(p34_nps, [0, 25, 50, 75, 100])],
        umbrales={f'>={t}': int(np.nansum(nps >= t)) for t in (0.0, 0.5, 1.0, 1.5, 2.0)},
        umbrales_masa_le700={f'>={t}': int(np.nansum((nps >= t) & (candm <= 700))) for t in (0.0, 0.5, 1.0, 1.5, 2.0)})
    log(f"NP_Score: {out['np_score']['umbrales']}")

    # 4) Libreria simulada de la linea A: pertenencia y vecinos de los paneles
    par = pd.read_parquet(LIB / 'parents.parquet', columns=['pool_row', 'key', 'con_consenso'])
    lib_smiles = json.loads((LIB / 'par_smiles.json').read_text(encoding='utf-8'))
    with_c = par[par.con_consenso].reset_index(drop=True)
    out['libreria'] = dict(universo=int(len(par)), con_consenso=int(len(with_c)), smiles=len(lib_smiles))
    rows = with_c.pool_row.values
    if rows.max() < len(P) and bool((P.key.values[rows] == with_c.key.values).all()):
        src = P.src.values[rows]
        out['libreria']['origen_con_consenso'] = {str(k): int(v) for k, v in pd.Series(src).value_counts().items()}
    else:
        out['libreria']['origen_con_consenso'] = 'pool_row no coincide con pool_meta; sin desglose'
    lib_keys = set(with_c.key.tolist())
    out['panel34']['en_libreria'] = int(sum(k in lib_keys for k in p34.key.tolist()))
    log(f"libreria: {len(with_c)} con consenso; {len(lib_smiles)} SMILES; panel34 en libreria: {out['panel34']['en_libreria']}")

    lib_list = lib_smiles if isinstance(lib_smiles, list) else list(lib_smiles.values())
    lib_fps = [f for f in (fp(s) for s in lib_list) if f is not None]
    out['libreria']['huellas'] = len(lib_fps)
    log(f"huellas de la libreria: {len(lib_fps)}")
    out['vecinos_panel34'] = neighbor_counts([fp(s) for s in p34.smiles.tolist()], lib_fps)
    log(f"vecinos panel34: {out['vecinos_panel34']}")
    rng = np.random.default_rng(SEED)
    pool_np = [cand[i] for i in np.flatnonzero((nps >= 1.0) & (candm <= 700))]
    sample = sorted(rng.choice(pool_np, size=min(300, len(pool_np)), replace=False).tolist()) if pool_np else []
    out['vecinos_muestra_np_like'] = neighbor_counts([fp(smiles[s]) for s in sample], lib_fps)
    log(f"vecinos muestra NP-like (300): {out['vecinos_muestra_np_like']}")

    # 5) Andamios: cuantas estructuras de train comparten andamio de Murcko con el panel de 34
    sc34 = {scaffold(s) for s in p34.smiles.tolist()} - {None, ''}
    tr_sc = pd.Series([scaffold(s) for s in smiles])
    out['andamios_panel34'] = dict(andamios=len(sc34), estructuras_train_con_esos_andamios=int(tr_sc.isin(sc34).sum()))
    log(f"andamios panel34: {out['andamios_panel34']}")

    out['segundos'] = round(time.time() - T0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    log(f"escrito {OUT}")


if __name__ == '__main__':
    main()
