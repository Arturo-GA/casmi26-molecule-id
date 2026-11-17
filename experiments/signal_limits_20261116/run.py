"""SL01: fixed-pool retrospective CPU pilot; see PROTOCOL.txt before running."""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[_v] = '1'
import ast
import collections
import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import ctypes
from ctypes import wintypes
from types import SimpleNamespace


class WindowsProcess:
    """stdlib-only process affinity and resident-memory monitoring."""
    def __init__(self):
        self.k = ctypes.WinDLL('kernel32', use_last_error=True)
        self.k.GetCurrentProcess.restype = wintypes.HANDLE
        self.k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        self.k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.handle = self.k.GetCurrentProcess()

    def cpu_affinity(self, cpus=None):
        if cpus is not None:
            mask = sum(1 << c for c in cpus)
            if not self.k.SetProcessAffinityMask(self.handle, ctypes.c_size_t(mask)):
                raise ctypes.WinError(ctypes.get_last_error())
        pmask, smask = ctypes.c_size_t(), ctypes.c_size_t()
        if not self.k.GetProcessAffinityMask(self.handle, ctypes.byref(pmask), ctypes.byref(smask)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [i for i in range(64) if pmask.value & (1 << i)]

    def memory_info(self):
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('peak_ws', 'working_set', 'peak_paged',
                 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
        info = Counters()
        info.cb = ctypes.sizeof(info)
        get_memory = ctypes.WinDLL('psapi').GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not get_memory(self.handle, ctypes.byref(info), info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return SimpleNamespace(rss=info.working_set)


PROCESS = WindowsProcess()
PROCESS.cpu_affinity([PROCESS.cpu_affinity()[0]])
START = time.monotonic()
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.optimize import linear_sum_assignment
from rdkit import Chem, RDLogger, __version__ as RDKIT_VERSION
from rdkit.Chem import rdMolDescriptors as D

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'experiments/claude_conjugados_aa_20261106'
R10 = ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload'
IDX = ROOT / 'experiments/claude_ciego_clase3_20261106/tools/analog_index'
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(R10))
from metric_key import metric_key as _uncached_metric_key
metric_key = lru_cache(maxsize=65536)(_uncached_metric_key)

EXPECTED_SHA = 'df8d3c3cda7bbd873c50a59ca621ab6324d01d3c73825a27dc7a5aeca574331b'
SEEDS = list(range(17, 36))
PROTON = 1.00782503223 - 0.000548579909065
WATER = 2 * 1.00782503223 + 15.99491461957
CO = 12 + 15.99491461957
CO2 = 12 + 2 * 15.99491461957
COOH = Chem.MolFromSmarts('[CX3](=O)[OX2H1]')
AMIDE = Chem.MolFromSmarts('[CX3](=O)[NX3]')
ALPHA = Chem.MolFromSmarts('[N]-[CX4]-[CX3](=O)O')
STRIP = [Chem.MolFromSmarts(s) for s in (
    '[CX3:1](=O)[NX3H1][CX4][CX3](=O)[OX2H1]',
    '[CX3:1](=O)[NX3H1]CCS(=O)(=O)[OX2H1]',
    '[CX3:1](=O)[NX3H1]CC[CX3](=O)[OX2H1]',
    '[CX3:1](=O)[NX3H1]CCC[CX3](=O)[OX2H1]')]
MAX_RSS = 0


def guard():
    global MAX_RSS
    rss = PROCESS.memory_info().rss
    MAX_RSS = max(MAX_RSS, rss)
    if rss > 1900 * 1024**2:
        raise RuntimeError('Memory guard: resident memory exceeds 1900 MiB')
    if time.monotonic() - START > 1100:
        raise RuntimeError('Time guard: 1100 seconds in authorized technical continuation')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return p


def acid_after_cut(m, c, n):
    """Return acid and amine components, only when amide is an acyclic bridge."""
    rw = Chem.RWMol(m)
    rw.RemoveBond(c, n)
    oh = rw.AddAtom(Chem.Atom(8))
    rw.AddBond(c, oh, Chem.BondType.SINGLE)
    try:
        cut = rw.GetMol()
        Chem.SanitizeMol(cut)
        atom_groups = Chem.GetMolFrags(cut, asMols=False)
        mol_groups = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=True)
        ci = next(i for i, group in enumerate(atom_groups) if c in group)
        ni = next(i for i, group in enumerate(atom_groups) if n in group)
        if ci == ni or len(atom_groups) != 2:
            return None
        return mol_groups[ci], mol_groups[ni]
    except Exception:
        return None


@lru_cache(maxsize=16384)
def reconstruct(product, aa_key, aa_mass):
    mol = Chem.MolFromSmiles(product)
    result = {}
    if mol is None:
        return result
    for match in mol.GetSubstructMatches(AMIDE):
        pair = acid_after_cut(mol, match[0], match[2])
        if pair is None:
            continue
        acid, amine = pair
        if abs(D.CalcExactMolWt(amine) - aa_mass) > 0.0001:
            continue
        if metric_key(Chem.MolToSmiles(amine)) == aa_key:
            smi = Chem.MolToSmiles(acid)
            key = metric_key(smi)
            if key:
                result[key] = dict(smiles=smi, mass=float(D.CalcExactMolWt(acid)))
    return result


def assignment(qm, qw, qp, rm, rw, rp):
    mask = (np.abs(qm[:, None] - rm[None, :]) <= 0.01) | (
        np.abs(qm[:, None] - (rm[None, :] + qp - rp)) <= 0.01)
    weights = np.where(mask, qw[:, None] * rw[None, :], 0)
    ri, ci = linear_sum_assignment(weights, maximize=True)
    valid = weights[ri, ci] > 0
    ri, ci = ri[valid], ci[valid]
    score = float(weights[ri, ci].sum())
    if score > 1 + 1e-6:
        raise AssertionError(f'One-to-one cosine outside unit bound: {score}')
    return min(1.0, score), ri.tolist(), ci.tolist()


def self_check():
    q = np.array([100.0, 100.005])
    w = np.ones(2) / np.sqrt(2)
    s, ri, ci = assignment(q, w, 200.0, np.array([100.0]), np.array([1.0]), 200.0)
    assert np.isclose(s, 1 / np.sqrt(2)) and len(set(ri)) == len(ri) == len(set(ci)) == 1
    assert float(w.sum()) > 1  # historical many-to-one failure reproduced
    return dict(collision_many_to_one=float(w.sum()), collision_one_to_one=s, status='PASS')


def metrics(ranks, mids):
    r = np.array([ranks[m] for m in mids], dtype=int)
    return dict(n=len(mids), top1=int((r == 1).sum()), top25=int(((r > 0) & (r <= 25)).sum()),
                mrr25=float(np.where((r > 0) & (r <= 25), 1 / np.maximum(r, 1), 0).mean()) if len(r) else None)


def main():
    checks = self_check()
    pf = OLD / 'results/products.json'
    assert sha(pf) == EXPECTED_SHA
    frozen = json.loads(pf.read_text(encoding='utf-8'))
    products, stats = frozen['products'], frozen['stats']
    strata = pd.read_csv(OLD / 'results/per_query.csv')
    steroid = sorted(strata.loc[strata.c3 & strata.conj_esteroide, 'molecule_id'])
    other_c3 = sorted(strata.loc[strata.c3 & ~strata.conj_esteroide, 'molecule_id'])
    eligible_controls = list(strata.loc[~strata.c3 & ~strata.conj_aa, 'molecule_id'])
    controls = sorted(eligible_controls, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:32]
    over_one = sorted(mid for mid, pp in products.items() if any(v['cos'] > 1 for _, v in pp))
    selected = sorted(set(steroid + other_c3 + controls + over_one))
    assert len(steroid) == 16 and len(other_c3) == 11 and len(over_one) == 8
    groups = dict(c3_steroid=steroid, c3_other=other_c3, controls=controls, historical_over_one=over_one, union=selected)
    manifest = dict(protocol_sha256=sha(HERE / 'PROTOCOL.txt'), code_sha256=sha(__file__),
                    technical_amendment_sha256=sha(HERE / 'TECHNICAL_AMENDMENT_01.txt'),
                    products_sha256=sha(pf), query_sha256=sha(R10 / 'queries.parquet'),
                    labels_sha256=sha(R10 / 'labels.json'), strata_sha256=sha(OLD / 'results/per_query.csv'),
                    identity_sha256=sha(IDX / 'identities.parquet'), rdkit=RDKIT_VERSION, seeds=SEEDS,
                    panel_groups=groups, retrospective_development=True, reservations_accessed=False)
    save('MANIFEST.json', manifest)
    print('PANEL', {k: len(v) for k, v in groups.items()}, flush=True)
    guard()

    # Only the global exclusion set is obtained here; no query/answer mapping enters scoring.
    excluded_keys = {item['key'] for item in json.loads((R10 / 'labels.json').read_text(encoding='utf-8'))}
    ids = pd.read_parquet(IDX / 'identities.parquet')
    excluded_idents = set(np.flatnonzero(ids.inchikey14.isin(excluded_keys).to_numpy()).tolist())
    # Read only the AA literal, never import or execute the historical runner.
    tree = ast.parse((OLD / 'run.py').read_text(encoding='utf-8'))
    aa = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'AA' for t in n.targets))
    aa_mol = {k: Chem.MolFromSmiles(s) for k, s in aa.items()}
    aa_key = {k: metric_key(s) for k, s in aa.items()}
    aa_info = {k: dict(mass=float(D.CalcExactMolWt(m)), alpha=m.HasSubstructMatch(ALPHA),
                       carboxyl=m.HasSubstructMatch(COOH)) for k, m in aa_mol.items()}
    candidates = {}
    needed = {'libre': set(), 'sin_aminoacido_terminal': set()}
    acid_details = {}
    n_key_disagreements = 0
    cache_path = OUT / 'reconstruction_cache.json'
    if cache_path.exists():
        rec = json.loads(cache_path.read_text(encoding='utf-8'))
        assert rec['products_sha256'] == EXPECTED_SHA and rec['selected'] == selected
        assert rec['rdkit'] == RDKIT_VERSION
        candidates, acid_details = rec['candidates'], rec['acid_details']
        needed = {k: set(v) for k, v in rec['needed'].items()}
        n_key_disagreements = rec['key_disagreements']
    else:
        for mid in selected:
            cc = []
            for key, value in products[mid]:
                guard()
                acids = reconstruct(value['smiles'], aa_key[value['aa']], aa_info[value['aa']]['mass'])
                acid_details.update(acids)
                needed[value['kind']].update(acids)
                pm = Chem.MolFromSmiles(value['smiles'])
                recalculated = metric_key(value['smiles'])
                n_key_disagreements += recalculated != key
                mass = D.CalcExactMolWt(pm)
                ppm = abs(mass - stats[mid]['M']) / stats[mid]['M'] * 1e6
                cc.append(dict(key=key, **value, acid_keys=sorted(acids), ppm=float(ppm),
                               parent_idents=[], historical_position=len(cc) + 1))
            candidates[mid] = cc
        save('reconstruction_cache.json', dict(products_sha256=EXPECTED_SHA, selected=selected,
             rdkit=RDKIT_VERSION, candidates=candidates, acid_details=acid_details,
             needed={k: sorted(v) for k, v in needed.items()}, key_disagreements=n_key_disagreements))
    assert n_key_disagreements == 0
    print('RECONSTRUCTION', sum(map(len, candidates.values())), 'products', {k: len(v) for k, v in needed.items()}, flush=True)
    parents = collections.defaultdict(set)
    for i, key in enumerate(ids.inchikey14):
        if i not in excluded_idents and key in needed['libre']:
            mol = Chem.MolFromSmiles(ids.smiles.iloc[i])
            if mol is not None and mol.HasSubstructMatch(COOH):
                parents[('libre', key)].add(i)
    scanned, cut_count = 0, 0
    required_masses = np.array(sorted(acid_details[k]['mass'] for k in needed['sin_aminoacido_terminal']))
    # Reconstruct historical stripped parents. This is chemistry-only, no target association.
    for i, smi in enumerate(ids.smiles):
        if i % 1000 == 0:
            guard()
        if i % 50000 == 0:
            print('PARENT_SCAN', i, '/', len(ids), 'seconds', round(time.monotonic() - START, 2), flush=True)
        if not needed['sin_aminoacido_terminal'] or i in excluded_idents or 'N' not in smi or 'O' not in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not mol.HasSubstructMatch(COOH):
            continue
        scanned += 1
        bonds = {(m[0], m[2]) for patt in STRIP for m in mol.GetSubstructMatches(patt)}
        for c, n in bonds:
            guard()
            pair = acid_after_cut(mol, c, n)
            if pair is None or pair[0].GetNumHeavyAtoms() < 8:
                continue
            cut_count += 1
            mass = D.CalcExactMolWt(pair[0])
            if not np.any(np.abs(required_masses - mass) <= 0.0001):
                continue
            key = metric_key(Chem.MolToSmiles(pair[0]))
            if key in needed['sin_aminoacido_terminal']:
                parents[('sin_aminoacido_terminal', key)].add(i)
    for mid, cc in candidates.items():
        for c in cc:
            c['parent_idents'] = sorted(set().union(*(parents[(c['kind'], k)] for k in c['acid_keys']))) if c['acid_keys'] else []
    used_parents = sorted({i for cc in candidates.values() for c in cc for i in c['parent_idents']})
    save('parent_mapping_cache.json', dict(identity_sha256=manifest['identity_sha256'],
         reconstruction_sha256=sha(cache_path), excluded_keys_sha256=hashlib.sha256('\n'.join(sorted(excluded_keys)).encode()).hexdigest(),
         parents=[dict(kind=kind, acid_key=key, identities=sorted(values)) for (kind, key), values in parents.items()],
         candidates=candidates))
    assert not set(used_parents) & excluded_idents
    print('PARENTS', len(used_parents), 'stripped_candidates_scanned', scanned, 'seconds', round(time.monotonic() - START, 2), flush=True)
    X = {n: np.load(IDX / f'{n}.npy', mmap_mode='r') for n in ('prec', 'mode', 'ident', 'mz', 'w')}
    order = np.argsort(X['ident'], kind='stable')
    starts = np.searchsorted(X['ident'][order], np.arange(len(ids) + 1))
    query_table = pd.read_parquet(R10 / 'queries.parquet')
    qspecs = {}
    for mid, rows in query_table[query_table.molecule_id.isin(selected)].groupby('molecule_id'):
        views = []
        for row in rows.itertuples():
            mz, it = np.asarray(row.ms2_mzs), np.asarray(row.ms2_normalized_intensities)
            keep = (mz < row.precursor_mz - 0.5) & (it >= 0.01)
            mz, it = mz[keep], it[keep]
            top = np.argsort(-it)[:16]
            if len(top):
                w = np.sqrt(it[top]); w = w / np.linalg.norm(w)
                views.append((mz[top].astype(np.float32), w.astype(np.float32), np.float32(row.precursor_mz),
                              1 if row.ionization_mode == 'positive' else -1))
        qspecs[mid] = views

    cache, pairs_scored = {}, 0
    def parent_score(mid, ident):
        nonlocal pairs_scored
        ck = (mid, ident)
        if ck in cache:
            return cache[ck]
        best = dict(cos=-1.0, old_cos=0.0, n_matches=0, old_n_matches=0, qview=None,
                    row=None, matched_q=[], matched_r=[], reference_count=0)
        for rr in order[starts[ident]:starts[ident + 1]]:
            guard()
            for qi, (qm, qw0, qp, mode) in enumerate(qspecs.get(mid, [])):
                if int(X['mode'][rr]) != mode:
                    continue
                rm0, rw0 = np.asarray(X['mz'][rr], dtype=np.float32), np.asarray(X['w'][rr], dtype=np.float32)
                keep = (rm0 > 0) & (rw0 > 0)
                rm, rw_orig = rm0[keep], rw0[keep]
                if not len(rm):
                    continue
                best['reference_count'] += 1
                rp = float(X['prec'][rr])
                mask = (np.abs(qm[:, None] - rm[None, :]) <= 0.01) | (
                    np.abs(qm[:, None] - (rm[None, :] + qp - rp)) <= 0.01)
                old = float(np.where(mask, qw0[:, None] * rw_orig[None, :], 0).max(axis=1).sum())
                if old > best['old_cos']:
                    best['old_cos'], best['old_n_matches'] = old, int(mask.any(axis=1).sum())
                qw = qw0.astype(float); qw /= np.linalg.norm(qw)
                rw = rw_orig.astype(float); rw /= np.linalg.norm(rw)
                cs, mqi, mri = assignment(qm.astype(float), qw, float(qp), rm.astype(float), rw, rp)
                pairs_scored += 1
                if cs > best['cos']:
                    best.update(cos=cs, n_matches=len(mqi), qview=qi, row=int(rr), matched_q=mqi, matched_r=mri)
        if best['cos'] < 0:
            best['cos'] = 0.0
        cache[ck] = best
        return best

    arm_names = ['mass_prior', 'many_to_one', 'one_to_one', 'block_residual']
    predictions, scores_out = {}, {}
    no_ref = 0
    for ix, mid in enumerate(selected):
        cc = candidates[mid]
        for c in cc:
            ps = [(i, parent_score(mid, i)) for i in c['parent_idents']]
            c['reference_count'] = sum(s['reference_count'] for _, s in ps)
            active = [(i, s) for i, s in ps if s['qview'] is not None]
            c.update(one_to_one=0.0, many_to_one=0.0, n_matches=0, block=0.0, selected_parent=None,
                     selected_ref_row=None, selected_qview=None, diagnostic_masses=[], block_peak_mzs=[])
            if active:
                ident, best = max(active, key=lambda x: (x[1]['cos'], -x[0]))
                c.update(one_to_one=best['cos'], many_to_one=max(s['old_cos'] for _, s in active),
                         n_matches=best['n_matches'], selected_parent=ident, selected_ref_row=best['row'], selected_qview=best['qview'])
                qm, qw, qp, mode = qspecs[mid][best['qview']]
                info = aa_info[c['aa']]
                masses = []
                if mode == 1:
                    masses.extend([info['mass'] + PROTON, info['mass'] + PROTON - WATER])
                    if info['alpha']:
                        masses.append(info['mass'] + PROTON - WATER - CO)
                else:
                    masses.append(info['mass'] - PROTON)
                    if info['carboxyl']:
                        masses.append(info['mass'] - PROTON - CO2)
                for acid_key in c['acid_keys']:
                    if ident in parents[(c['kind'], acid_key)]:
                        masses.append(acid_details[acid_key]['mass'] + mode * PROTON)
                masses = sorted(set(m for m in masses if m > 0 and m < float(qp) - 0.5))
                unexplained = np.ones(len(qm), dtype=bool)
                unexplained[best['matched_q']] = False
                supports = np.any(np.abs(qm[:, None].astype(float) - np.asarray(masses)[None, :]) <= 0.01, axis=1) if masses else np.zeros(len(qm), bool)
                signal = supports & unexplained
                w2 = qw.astype(float)**2; w2 /= w2.sum()
                c['block'] = float(w2[signal].sum())
                c['diagnostic_masses'] = masses
                c['block_peak_mzs'] = qm[signal].astype(float).tolist()
            else:
                no_ref += 1
            c['block_residual'] = c['one_to_one'] + (1 - c['one_to_one']) * c['block']
        def tie(c):
            return (round(c['ppm'], 4), c['key'])
        ordered = {}
        ordered['mass_prior'] = sorted(cc, key=lambda c: (round(c['ppm'], 4), -c['reference_count'], c['key']))
        for arm in arm_names[1:]:
            ordered[arm] = sorted(cc, key=lambda c: (-c[arm], *tie(c)))
        ordered['one_to_one_gate'] = [c for c in ordered['one_to_one'] if c['one_to_one'] >= 0.3 and c['n_matches'] >= 3]
        ordered['historical_all'] = cc
        ordered['historical_gate'] = [c for c in cc if c['tag'] == 'gated']
        values = np.array([c['block'] for c in cc])
        for seed in SEEDS:
            # Stable query-specific seeds avoid dependence on which queries were processed first.
            rng = np.random.default_rng(seed ^ int(hashlib.sha256(mid.encode()).hexdigest()[:8], 16))
            perm = rng.permutation(values)
            perm_scores = {c['key']: c['one_to_one'] + (1 - c['one_to_one']) * float(b) for c, b in zip(cc, perm)}
            ordered[f'permutation_{seed}'] = sorted(cc, key=lambda c: (-perm_scores[c['key']], *tie(c)))
        predictions[mid] = {arm: dict(ranking=[c['key'] for c in ll], slots25=([c['key'] for c in ll[:25]] + [None] * max(0, 25 - len(ll)))) for arm, ll in ordered.items()}
        scores_out[mid] = cc
        if ix % 10 == 0:
            print('SCORED', ix + 1, '/', len(selected), 'pairs', pairs_scored, 'seconds', round(time.monotonic() - START, 2), flush=True)
    p_pred = save('predictions.json', predictions)
    p_score = save('candidate_scores.json', scores_out)
    freeze = dict(predictions_sha256=sha(p_pred), scores_sha256=sha(p_score), manifest_sha256=sha(OUT / 'MANIFEST.json'),
                  seconds_before_label_join=round(time.monotonic() - START, 3), prediction_queries=len(predictions),
                  scoring_complete=True, label_use_before_freeze='global identity blacklist only; historical strata for fixed panel')
    save('PREDICTIONS_FREEZE.json', freeze)
    print('FROZEN', freeze['predictions_sha256'], flush=True)

    # Only now associate each query with its historical answer.
    labels = {r['molecule_id']: r for r in json.loads((R10 / 'labels.json').read_text(encoding='utf-8'))}
    all_arms = list(next(iter(predictions.values())))
    ranks = {arm: {} for arm in all_arms}
    for mid in selected:
        truth = labels[mid]['key']
        for arm in all_arms:
            keys = predictions[mid][arm]['ranking']
            ranks[arm][mid] = keys.index(truth) + 1 if truth in keys else 0
    by_group = {}
    for group, mids in groups.items():
        summary = {arm: metrics(ranks[arm], mids) for arm in all_arms if not arm.startswith('permutation_')}
        perm_metrics = [metrics(ranks[f'permutation_{s}'], mids) for s in SEEDS]
        summary['permutation_summary'] = {m: dict(mean=float(np.mean([x[m] for x in perm_metrics])),
                                                  min=float(min(x[m] for x in perm_metrics)), max=float(max(x[m] for x in perm_metrics)))
                                            for m in ('top1', 'top25', 'mrr25')}
        summary['permutation_all_seeds'] = [dict(seed=s, **v) for s, v in zip(SEEDS, perm_metrics)]
        summary['block_vs_one_to_one'] = dict(
            top1_gained=sum(ranks['block_residual'][m] == 1 and ranks['one_to_one'][m] != 1 for m in mids),
            top1_lost=sum(ranks['block_residual'][m] != 1 and ranks['one_to_one'][m] == 1 for m in mids),
            delta_mrr25=summary['block_residual']['mrr25'] - summary['one_to_one']['mrr25'])
        by_group[group] = summary
    coverage = {}
    full_groups = dict(all512=sorted(products), c3_steroid=steroid, c3_other=other_c3,
                       non_c3_aa=sorted(strata.loc[~strata.c3 & strata.conj_aa, 'molecule_id']),
                       non_c3_non_aa=sorted(eligible_controls))
    for name, mids in full_groups.items():
        rr = {}
        for mid in mids:
            keys = [k for k, _ in products[mid]]
            truth = labels[mid]['key']
            rr[mid] = keys.index(truth) + 1 if truth in keys else 0
        coverage[name] = dict(**metrics(rr, mids), reachable_any=int(sum(r > 0 for r in rr.values())))
    detailed = []
    for mid in selected:
        truth = labels[mid]['key']
        candidate = next((c for c in scores_out[mid] if c['key'] == truth), None)
        detailed.append(dict(molecule_id=mid, groups=[g for g, mm in groups.items() if mid in mm and g != 'union'],
                             true_key=truth, ranks={arm: ranks[arm][mid] for arm in all_arms if not arm.startswith('permutation_')},
                             true_candidate=candidate, n_candidates=len(scores_out[mid])))
    save('per_query.json', detailed)
    guard()
    summary = dict(status='COMPLETE', retrospective_development=True, no_Bstar_comparison=True,
                   coverage_full_historical_pool=coverage, groups=by_group, checks=checks,
                   audit=dict(selected_queries=len(selected), selected_products=sum(map(len, candidates.values())),
                              excluded_exact_reference_identities=len(excluded_idents), used_parent_identities=len(used_parents),
                              candidates_without_compatible_reference=no_ref, pairs_scored=pairs_scored,
                              recomputed_many_to_one_above_one=sum(c['many_to_one'] > 1 for cc in scores_out.values() for c in cc),
                              one_to_one_max=max(c['one_to_one'] for cc in scores_out.values() for c in cc),
                              old_stored_score_disagreements_gt_0006=sum(abs(c['many_to_one'] - c['cos']) > 0.0006 for cc in scores_out.values() for c in cc),
                              queries_with_variable_block=sum(len({round(c['block'], 10) for c in cc}) > 1 for cc in scores_out.values()),
                              products_with_block_signal=sum(c['block'] > 0 for cc in scores_out.values() for c in cc),
                              official_key_disagreements=n_key_disagreements),
                   seconds=round(time.monotonic() - START, 3), peak_observed_rss_mib=round(MAX_RSS / 1024**2, 2),
                   CPU_affinity=PROCESS.cpu_affinity(), seeds=SEEDS, freeze=freeze)
    save('summary.json', summary)
    print(json.dumps({'status': summary['status'], 'seconds': summary['seconds'], 'audit': summary['audit'],
                      'c3_steroid': by_group['c3_steroid']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save('INCOMPLETE.json', dict(status='INCOMPLETE', error=repr(exc), seconds=round(time.monotonic() - START, 3),
                                     peak_observed_rss_mib=round(MAX_RSS / 1024**2, 2)))
        raise
