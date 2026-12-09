"""Canal de la linea A: padres del pool por evidencia simulada -> derivados de un paso -> orden por espectro simulado.

Modulo unico para Kaggle y para la comprobacion local. No lee datos por su cuenta: recibe la libreria de padres, las
claves del pool, las moleculas (espectros [M+H]+ y precursor) y una funcion que simula espectros. Usa lib.py (evidencia
de padre, copia de las funciones publicas de vt_core) y derive.py (generador propio, congelado en la prueba de extremo
a extremo). Lo medido en local esta en experiments/parent_anchor_e2e_20261206/RESULTS.txt.

    lists, info = run_channel(molecules, parents, pool_keys, simulate, log=print)

molecules: [dict(id, rows=[(precursor_mz, mzs, intensidades)])] con los espectros [M+H]+ de cada molecula.
parents  : ParentLibrary (consensos simulados de las estructuras del pool sin espectro en train).
pool_keys: conjunto de claves de la metrica de todo el pool (los derivados que ya son estructuras del pool se descartan).
simulate : f(lista de SMILES) -> {smiles: [(mz, it), (mz, it), (mz, it)]} con las predicciones a 20/40/60 eV.
"""
import json
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

import derive as D
import lib as L

RDLogger.DisableLog('rdApp.*')
HPLUS, PROTON = '[M+H]+', 1.007276
ERR_LO, ERR_HI = -3.0, 4.6        # ppm de (masa medida - masa exacta) / masa exacta: ventana del nivel virtual publico (timsTOF)
K_PARENTS, K_OUT, Q_ROWS = 10, 25, 16
_TAUT = None


def metric_key(smiles):
    """Clave de la metrica: InChIKey14 del tautomero canonico (igual que chem.score_key del pipeline)."""
    global _TAUT
    if _TAUT is None:
        _TAUT = rdMolStandardize.TautomerEnumerator()
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        ik = Chem.MolToInchiKey(_TAUT.Canonicalize(mol))
        return ik[:14] if ik else None
    except Exception:
        return None


class ParentLibrary:
    """Consensos simulados por estructura, ordenados por masa. Archivos: par_mass.npy, par_off.npy, par_mz.npy, par_w.npy,
    par_smiles.json (misma fila)."""
    def __init__(self, folder):
        f = Path(folder)
        self.mass = np.load(f / 'par_mass.npy')
        self.off = np.load(f / 'par_off.npy')
        self.mz = np.load(f / 'par_mz.npy', mmap_mode='r')
        self.w = np.load(f / 'par_w.npy', mmap_mode='r')
        self.smiles = json.loads((f / 'par_smiles.json').read_text(encoding='utf-8'))
        assert len(self.mass) == len(self.smiles) == len(self.off) - 1 and (np.diff(self.mass) >= 0).all()

    def __len__(self):
        return len(self.mass)

    def cons(self, i):
        a, b = int(self.off[i]), int(self.off[i + 1])
        if b - a < 3:
            return None
        return float(self.mass[i]) + PROTON, np.asarray(self.mz[a:b], np.float64), np.asarray(self.w[a:b], np.float64)


def target_mass(rows):
    return float(np.median([r[0] for r in rows])) - PROTON


def candidate_parents(parents, target, edits):
    """{fila de la libreria: [(nombre, signo)]}: padres cuya masa mas o menos un grupo cae en la ventana de la consulta."""
    lo_d, hi_d = target / (1 + ERR_HI * 1e-6), target / (1 + ERR_LO * 1e-6)
    out = {}
    for name, sign, grp, gm in edits:
        a = int(np.searchsorted(parents.mass, lo_d - sign * gm, 'left')); b = int(np.searchsorted(parents.mass, hi_d - sign * gm, 'right'))
        for i in range(a, b):
            out.setdefault(i, []).append((name, sign))
    return out


def stage_parents(mol, parents, edits, k=K_PARENTS):
    """Consulta -> padres ordenados por evidencia (los k primeros) y sus derivados con clave simple."""
    rows = mol['rows'][:Q_ROWS]
    qc = L.ps_consensus(rows) if rows else None
    rec = dict(id=mol['id'], qc=qc, n_parents=0, top=[], cands={})
    if qc is None:
        return rec
    tgt = target_mass(rows)
    cand = candidate_parents(parents, tgt, edits)
    rec['n_parents'] = len(cand)
    if not cand:
        return rec
    idx = np.fromiter(cand.keys(), np.int64, len(cand))
    ev = np.zeros(len(idx))
    for n, i in enumerate(idx.tolist()):
        c = parents.cons(i)
        if c is not None:
            s, m = L.ps_modcos(qc, c)
            ev[n] = s if m >= L.PS_MINM else 0.0
    order = np.lexsort((idx, -ev))[:k]
    lo_d, hi_d = tgt / (1 + ERR_HI * 1e-6), tgt / (1 + ERR_LO * 1e-6)
    for r, o in enumerate(order.tolist(), start=1):
        i = int(idx[o]); pm = Chem.MolFromSmiles(parents.smiles[i])
        rec['top'].append(dict(row=i, rank=r, ev=float(ev[o]), smiles=parents.smiles[i], edits=[f"{'+' if s > 0 else '-'}{n}" for n, s in cand[i]]))
        if pm is None:
            continue
        for name, sign in cand[i]:
            for key, smi in D.derivatives(pm, name, sign).items():
                c = rec['cands'].get(key)
                if c is None:
                    rec['cands'][key] = dict(smiles=smi, parent_rank=r, parent_ev=float(ev[o]))
    return rec


def sim_consensus(smi, preds):
    if not preds or len(preds) != 3 or any(p is None for p in preds):
        return None
    m = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))
    return L.ps_consensus([(m + PROTON, np.asarray(p[0], np.float64), np.asarray(p[1], np.float64)) for p in preds])


def stage_rank(rec, sims, pool_keys, key_fn, hidden_key=None, k=K_OUT):
    """Ordena los derivados por el coseno sin desplazamiento con su espectro simulado y arma la lista final.
    key_fn(smiles) -> clave de la metrica; solo se calcula para los candidatos que se recorren hasta llenar la lista."""
    qc = rec['qc']; scored = []
    for key, c in rec['cands'].items():
        sc = sim_consensus(c['smiles'], sims.get(c['smiles']))
        s = 0.0
        if sc is not None and qc is not None:
            v, m = L.ps_modcos(qc, sc, shifted=False)
            s = v if m >= L.PS_MINM else 0.0
        scored.append((s, c['parent_ev'], c['smiles'], c['parent_rank']))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out, seen = [], set()
    for s, pe, smi, pr in scored:
        mk = key_fn(smi)
        if mk is None or mk in seen or (mk in pool_keys and mk != hidden_key):
            continue
        seen.add(mk); out.append(dict(smiles=smi, mkey=mk, s_sim=float(s), parent_ev=float(pe), parent_rank=int(pr)))
        if len(out) >= k:
            break
    return out


class KeyCache:
    """Clave de la metrica con memoria. Pasado el tope de tiempo usa el InChIKey14 simple (sin tautomero canonico)."""
    def __init__(self, budget_s=1500.0):
        self.cache = {}; self.t = 0.0; self.budget = float(budget_s); self.n_plain = 0

    def __call__(self, smi):
        if smi not in self.cache:
            t0 = time.time()
            if self.t <= self.budget:
                k = metric_key(smi)
            else:
                m = Chem.MolFromSmiles(smi); ik = Chem.MolToInchiKey(m) if m is not None else ''
                k = ik[:14] if ik else None; self.n_plain += 1
            self.cache[smi] = k; self.t += time.time() - t0
        return self.cache[smi]


def simulation_order(recs):
    """SMILES a simular, primero los derivados de los padres mejor puestos de todas las moleculas."""
    by_rank = {}
    for r in recs:
        for c in r['cands'].values():
            by_rank.setdefault(c['parent_rank'], []).append(c['smiles'])
    out, seen = [], set()
    for rk in sorted(by_rank):
        for s in by_rank[rk]:
            if s not in seen:
                seen.add(s); out.append(s)
    return out


def run_channel(molecules, parents, pool_keys, simulate, hidden=None, k_parents=K_PARENTS, key_budget_s=1500.0, log=print):
    """-> (listas {id: [dict(smiles, mkey, s_sim, parent_ev, parent_rank)]}, info)"""
    t0 = time.time(); edits = L.edit_table(); recs = []
    for n, mol in enumerate(molecules):
        recs.append(stage_parents(mol, parents, edits, k_parents))
        if (n + 1) % 100 == 0:
            log(f'[canal] padres y derivados: {n + 1} de {len(molecules)} moleculas, {time.time() - t0:.0f} s')
    todo = simulation_order(recs)
    t1 = time.time()
    log(f'[canal] {len(molecules)} moleculas, {sum(bool(r["cands"]) for r in recs)} con derivados, {len(todo)} estructuras a simular ({t1 - t0:.0f} s)')
    sims = simulate(todo) if todo else {}
    t2 = time.time()
    keys = KeyCache(key_budget_s)
    lists = {}
    for n, r in enumerate(recs):
        lists[r['id']] = stage_rank(r, sims, pool_keys, keys, (hidden or {}).get(r['id']))
        if (n + 1) % 100 == 0:
            log(f'[canal] listas: {n + 1} de {len(recs)} moleculas, {time.time() - t2:.0f} s, {len(keys.cache)} claves')
    t3 = time.time()
    info = dict(n_molecules=len(molecules), n_with_query=int(sum(r['qc'] is not None for r in recs)),
                n_with_parents=int(sum(r['n_parents'] > 0 for r in recs)), n_with_cands=int(sum(bool(r['cands']) for r in recs)),
                n_with_list=int(sum(bool(v) for v in lists.values())), n_to_simulate=len(todo),
                n_simulated=int(sum(1 for s in todo if sims.get(s) and all(p is not None for p in sims[s]))),
                n_keys=len(keys.cache), n_keys_plain=keys.n_plain,
                seconds=dict(parents=round(t1 - t0, 1), simulate=round(t2 - t1, 1), rank_and_keys=round(t3 - t2, 1), keys=round(keys.t, 1)),
                per_molecule={r['id']: dict(n_parents=r['n_parents'], n_cands=len(r['cands']), top=r['top'][:3]) for r in recs})
    return lists, info
