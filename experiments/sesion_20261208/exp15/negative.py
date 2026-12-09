"""Blind negative-mode FIORA ranking over a fixed window of baseline isomers."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from audit_lists import HERE, PANELS, PROTON, digest, lists, scorer


ENERGIES = (10, 20, 40)
SALT = 'exp15-negative-pilot-2026-12-08\n'
UPSTREAM = HERE / 'fiora_upstream'
RECEIPT = UPSTREAM / 'receipt.json'
MODEL = UPSTREAM / 'fiora/resources/models/fiora_OS_v1.0.0.pt'
WEIGHTS = MODEL.with_name(MODEL.stem + '_state.pt')
CONFIG = MODEL.with_name(MODEL.stem + '_params.json')
TRACKED = [HERE / 'NEGATIVO_PROTOCOLO.md', Path(__file__), WEIGHTS, CONFIG, RECEIPT]


def write_locked(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Frozen file would change: {path}')
    else:
        path.write_bytes(raw)


def lock_json(path, value):
    write_locked(path, (json.dumps(value, indent=2) + '\n').encode('utf-8'))


@lru_cache(maxsize=4000)
def neutral(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
        return None, None
    return rdMolDescriptors.CalcMolFormula(mol), Descriptors.ExactMolWt(mol)


def hashes(panel):
    replay, source = PANELS[panel]
    q = source / 'blind/casmi_blind_panel.parquet'
    b = replay / 'replay_ranked.csv'
    audit = json.loads((replay / 'replay_audit.json').read_bytes())
    assert digest(q) == audit['query_sha'] and digest(b) == audit['final_sha']
    artifact = json.loads(RECEIPT.read_bytes())
    for path in (WEIGHTS, CONFIG):
        assert digest(path) == artifact['files'][path.relative_to(UPSTREAM).as_posix()]
    return q, b, {str(path.relative_to(HERE.parent)): digest(path) for path in [q, b, *TRACKED]}


def scans(path):
    queries = pd.read_parquet(path)
    return queries[queries.adduct.eq('[M-H]-')].sort_values('spectrum_id').drop_duplicates('molecule_id').set_index(
        'molecule_id')


def prepare(panel, dest):
    query, base, digests = hashes(panel)
    official = scorer()
    key = lru_cache(maxsize=None)(official['canonicalize_smiles_to_ik14'])
    measured = scans(query)
    native = lists(base)
    windows = {}
    coverage = {k: 0 for k in ('negative', 'mass_compatible', 'isomer_window')}
    for mid, row in measured.iterrows():
        coverage['negative'] += 1
        neutral_mass = row.precursor_mz + PROTON
        candidates = [(s, i, f) for i, s in enumerate(native[mid], 1)
                      for f, m in [neutral(s)] if f and abs(m - neutral_mass) <= neutral_mass * 1e-5]
        if not candidates:
            continue
        coverage['mass_compatible'] += 1
        formula = candidates[0][2]
        unique = {}
        for s, rank, f in candidates:
            if f == formula and (identity := key(s)):
                unique.setdefault(identity, dict(smiles=s, metric_key=identity, native_rank=rank))
        if len(unique) < 2:
            continue
        coverage['isomer_window'] += 1
        windows[mid] = dict(formula=formula, candidates=list(unique.values()), spectrum_id=row.spectrum_id)
    ordered = sorted(windows, key=lambda mid: sha256((SALT + mid).encode('utf-8')).digest())[:24]
    fiora_input = []
    records = []
    for mid in ordered:
        row = windows[mid]
        donor = min((other for other in measured.index if other != mid),
                    key=lambda other: (abs(measured.at[other, 'precursor_mz'] - measured.at[mid, 'precursor_mz']), other))
        for number, candidate in enumerate(row['candidates']):
            token = f'{mid}_{number:02d}'
            candidate['token'] = token
            for energy in ENERGIES:
                fiora_input.append((f'{token}_{energy}', candidate['smiles'], '[M-H]-', energy, 'HCD'))
        records.append(dict(molecule_id=mid, donor_id=donor, **row))
    assert records
    fiora_frame = pd.DataFrame(fiora_input, columns=['Name', 'SMILES', 'Precursor_type', 'CE', 'Instrument_type'])
    fiora_path = dest / 'fiora_input.csv'
    write_locked(fiora_path, fiora_frame.to_csv(index=False, lineterminator='\n').encode('utf-8'))
    lock_json(dest / 'frozen_input.json', dict(inputs=digests, coverage=coverage, n_selected=len(records),
              n_model_inputs=len(fiora_input), candidates=records, fiora_input_sha256=digest(fiora_path)))
    print(panel, coverage, len(records), len(fiora_input), flush=True)


def check_inputs(panel, dest):
    q, _, digests = hashes(panel)
    lock = json.loads((dest / 'frozen_input.json').read_bytes())
    if lock['inputs'] != digests or lock['fiora_input_sha256'] != digest(dest / 'fiora_input.csv'):
        raise ValueError('Changed pre-simulation inputs')
    return q, lock


def infer(panel, dest):
    _, lock = check_inputs(panel, dest)
    artifact = json.loads(RECEIPT.read_bytes())
    assert all(digest(UPSTREAM / name) == value for name, value in artifact['files'].items())
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [UPSTREAM, HERE / 'site'])),
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    mgf = dest / 'fiora.mgf'
    if mgf.is_file():
        raise ValueError('Frozen FIORA output already exists')
    start = perf_counter()
    subprocess.run([sys.executable, '-Bu', '-m', 'fiora.cli.predict', '-i', str(dest / 'fiora_input.csv'),
                    '-o', str(mgf), '--model', str(MODEL), '--dev', 'cpu'], env=env, check=True)
    lock_json(dest / 'fiora_receipt.json', dict(input_sha256=lock['fiora_input_sha256'],
              mgf_sha256=digest(mgf), checkpoint_sha256=digest(WEIGHTS),
              device='cpu', elapsed_seconds=perf_counter()-start))


def read_mgf(path):
    out = {}
    for block in path.read_text(encoding='utf-8').split('BEGIN IONS')[1:]:
        fields, mz, intensity = {}, [], []
        for r in block.strip().splitlines():
            if r == 'END IONS':
                break
            if '=' in r:
                k, _, v = r.partition('=')
                fields[k] = v
            elif r:
                mass, signal = map(float, r.split()[:2])
                mz.append(mass)
                intensity.append(signal)
        if fields['TITLE'] in out or fields['PRECURSORTYPE'] != '[M-H]-':
            raise ValueError('Unexpected FIORA annotation')
        out[fields['TITLE']] = normalized(mz, intensity, float(fields['PRECURSOR_MZ']))
    return out


def normalized(mz, intensity, precursor):
    masses, signals = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    take = (masses > 0) & np.isfinite(masses) & (signals > 0) & np.isfinite(signals) & (masses < precursor - .05)
    masses, signals = masses[take], np.sqrt(signals[take])
    order = np.argsort(masses)
    size = np.linalg.norm(signals)
    return masses[order], signals[order] / size if size else signals


def cosine(a, b):
    am, ai = a
    bm, bi = b
    start = np.searchsorted(bm, am - .02)
    stop = np.searchsorted(bm, am + .02, side='right')
    pairs = sorted(((ai[i] * bi[j], i, j) for i, (lo, hi) in enumerate(zip(start, stop, strict=True))
                    for j in range(lo, hi)), reverse=True)
    used_i, used_j, value = set(), set(), 0.
    for score, i, j in pairs:
        if i not in used_i and j not in used_j:
            value += score
            used_i.add(i)
            used_j.add(j)
    return float(value)


def rank(panel, dest):
    query, lock = check_inputs(panel, dest)
    mgf = dest / 'fiora.mgf'
    assert digest(mgf) == json.loads((dest / 'fiora_receipt.json').read_bytes())['mgf_sha256']
    model = read_mgf(mgf)
    q = scans(query)
    predictions = []
    for row in lock['candidates']:
        mid = row['molecule_id']
        actual, unrelated = q.loc[mid], q.loc[row['donor_id']]
        real = normalized(actual.ms2_mzs, actual.ms2_normalized_intensities, actual.precursor_mz)
        donor_shift = np.asarray(unrelated.ms2_mzs) + actual.precursor_mz - unrelated.precursor_mz
        control = normalized(donor_shift, unrelated.ms2_normalized_intensities, actual.precursor_mz)
        for candidate in row['candidates']:
            predicted = [model.get(f'{candidate["token"]}_{energy}') for energy in ENERGIES]
            scored = [dict(real=cosine(real, p), control=cosine(control, p)) if p and len(p[0]) else None
                      for p in predicted]
            predictions.append(dict(molecule_id=mid, donor_id=row['donor_id'], **candidate, cosines=scored))
    lock_json(dest / 'predictions.json', dict(frozen_input_sha256=digest(dest / 'frozen_input.json'),
              mgf_sha256=digest(mgf), predictions=predictions))
    print('frozen negative scores', len(predictions), digest(dest / 'predictions.json'), flush=True)


def evaluate(panel, dest):
    query, lock = check_inputs(panel, dest)
    p = json.loads((dest / 'predictions.json').read_bytes())
    assert p['frozen_input_sha256'] == digest(dest / 'frozen_input.json')
    assert p['mgf_sha256'] == digest(dest / 'fiora.mgf')
    labels = pd.read_json(PANELS[panel][1] / 'labels.json').set_index('molecule_id')
    qc = json.loads((PANELS[panel][1] / 'label_qc.json').read_bytes())
    assert panel == 'rypar' and isinstance(qc, dict)
    excluded = set(labels.index[labels.name.str.casefold().eq('isoacteoside')])
    groups = defaultdict(list)
    for row in p['predictions']:
        groups[row['molecule_id']].append(row)
    outcomes = []
    for mid, rows in groups.items():
        truth = labels.at[mid, 'truth_metric_key']
        native = [r['metric_key'] for r in rows]
        active = all(all(r['cosines']) for r in rows)
        rr = {}
        for arm in ('real', 'control'):
            keys, scores = native, []
            if active:
                scores = sorted(((float(np.mean([s[arm] for s in r['cosines']])), r['metric_key'])
                                 for r in rows), key=lambda item: -item[0])
                if scores[0][0] > scores[1][0]:
                    keys = [k for _, k in scores]
            rr[arm] = keys.index(truth) + 1 if truth in keys else 0
            rr[f'{arm}_changed_top'] = keys[0] != native[0]
        outcomes.append(dict(molecule_id=mid, n_candidates=len(rows), scored=active, source_qc=mid not in excluded,
                             native=native.index(truth) + 1 if truth in native else 0, **rr))
    frame = pd.DataFrame(outcomes)
    frame.to_csv(dest / 'paired.csv', index=False)
    summary = {}
    for name, cohort in [('all', frame), ('source_qc', frame[frame.source_qc])]:
        covered = cohort[cohort.native.gt(0)]
        row = dict(n=len(cohort), truth_coverage=len(covered), fully_scored=int(cohort.scored.sum()))
        for arm in ('native', 'real', 'control'):
            row[arm] = dict(top1=int(cohort[arm].eq(1).sum()),
                           mrr_selected=float((1/cohort[arm].replace(0, np.inf)).mean()),
                           mrr_covered=float((1/covered[arm]).mean()) if len(covered) else None)
        row['real_top_changes'] = int(cohort.real_changed_top.sum())
        row['control_top_changes'] = int(cohort.control_changed_top.sum())
        row['real_promotions'] = int((covered.real < covered.native).sum())
        row['real_demotions'] = int((covered.real > covered.native).sum())
        summary[name] = row
    report = dict(query_sha256=digest(query), blind_predictions_sha256=digest(dest / 'predictions.json'),
                  model_sha256=digest(WEIGHTS), blind_selection=lock['coverage'], summary=summary)
    (dest / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'infer', 'rank', 'evaluate'])
    parser.add_argument('--panel', choices=['rypar'], default='rypar')
    args = parser.parse_args()
    dest = HERE / f'{args.panel}_negative'
    dest.mkdir(exist_ok=True)
    globals()[args.operation](args.panel, dest)
