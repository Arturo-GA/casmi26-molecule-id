"""Blind FIORA selection of formula-compatible Exp16 products."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit_lists import PANELS, PROTON, ROOT, digest, lists, scorer
from negative import CONFIG, ENERGIES, MODEL, RECEIPT, UPSTREAM, WEIGHTS
from negative import cosine, lock_json, neutral, normalized, read_mgf, scans, write_locked


CACHE = HERE.parent / 'rypar_negative'
SQUARES = ROOT / 'exp16'


def evidence(panel):
    base_dir, panel_dir = PANELS[panel]
    matrix = SQUARES / panel
    raw_query = panel_dir / 'blind/casmi_blind_panel.parquet'
    matrix_path = matrix / 'predictions.parquet'
    freeze_path = matrix / 'freeze.json'
    stamp = json.loads(freeze_path.read_bytes())
    if (digest(raw_query) != stamp['inputs']['casmi_blind_panel.parquet']
            or digest(matrix_path) != stamp['output_sha']
            or digest(SQUARES / 'squares.py') != stamp['code_sha']
            or digest(SQUARES / 'PROTOCOL.md') != stamp['protocol_sha']):
        raise ValueError('Changed blind Exp16 source')
    base = base_dir / 'replay_ranked.csv'
    base_stamp = json.loads((base_dir / 'replay_audit.json').read_bytes())
    if digest(base) != base_stamp['final_sha'] or stamp['inputs']['casmi_blind_panel.parquet'] != base_stamp['query_sha']:
        raise ValueError('Changed .531 base or query')
    actual = json.loads(RECEIPT.read_bytes())
    for path in (WEIGHTS, CONFIG):
        if digest(path) != actual['files'][path.relative_to(UPSTREAM).as_posix()]:
            raise ValueError('Changed public FIORA checkpoint')
    prior = json.loads((CACHE / 'fiora_receipt.json').read_bytes())
    paths = [base, raw_query, matrix_path, freeze_path, WEIGHTS, CONFIG, RECEIPT,
             HERE / 'PROTOCOL.md', Path(__file__), HERE.parent / 'negative.py',
             CACHE / 'fiora_input.csv', CACHE / 'fiora.mgf', CACHE / 'fiora_receipt.json']
    digests = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    if (prior['checkpoint_sha256'] != digest(WEIGHTS)
            or prior['mgf_sha256'] != digest(CACHE / 'fiora.mgf')
            or prior['input_sha256'] != digest(CACHE / 'fiora_input.csv')):
        raise ValueError('Changed prior simulated spectra cache')
    return raw_query, base, matrix_path, digests


def cached_simulations():
    prior = pd.read_csv(CACHE / 'fiora_input.csv', keep_default_na=False)
    mgf = read_mgf(CACHE / 'fiora.mgf')
    return {(s, int(e)): mgf[name] for name, s, adduct, e, instrument in prior.itertuples(index=False)
            if adduct == '[M-H]-' and instrument == 'HCD' and name in mgf and len(mgf[name][0])}


def prepare(panel, out):
    _, source = PANELS[panel]
    raw_query = source / 'blind/casmi_blind_panel.parquet'
    measured = scans(raw_query)
    if measured.empty:
        lock_json(out / 'scope.json', dict(panel=panel, negative_queries=0, query_sha256=digest(raw_query)))
        print(f'{panel}: no deprotonated spectra', flush=True)
        return
    q_path, base_path, proposed, digests = evidence(panel)
    generated = pd.read_parquet(proposed, columns=['molecule_id', 'metric_key', 'smiles'])
    generated_groups = dict(tuple(generated.groupby('molecule_id')))
    key = lru_cache(maxsize=20000)(scorer()['canonicalize_smiles_to_ik14'])
    base = lists(base_path)
    prior = cached_simulations()
    windows, count = [], Counter()
    pairs = {}
    for mid in sorted(generated_groups.keys() & set(measured.index)):
        exact_mass = measured.at[mid, 'precursor_mz'] + PROTON
        count['negative_with_matrix'] += 1
        candidates = [(s, f) for s in base[mid] for f, m in [neutral(s)]
                      if f and abs(m - exact_mass) <= exact_mass * 1e-5]
        if not candidates:
            continue
        count['negative_with_native_formula'] += 1
        anchor = candidates[0][1]
        native = {}
        for s, f in candidates:
            if f == anchor and (k := key(s)):
                native.setdefault(k, dict(smiles=s, metric_key=k, source='native'))
        opposers = {}
        for _, claimed, s in generated_groups[mid].itertuples(index=False):
            f, mass = neutral(s)
            if f != anchor or abs(mass - exact_mass) > exact_mass * 1e-5:
                continue
            k = key(s)
            if k != claimed:
                raise ValueError('Generated metric key differs from official scorer')
            if k and k not in native and all(k != key(x) for x in base[mid]):
                opposers.setdefault(k, dict(smiles=s, metric_key=k, source='matrix'))
        if not native or not opposers:
            continue
        count['eligible'] += 1
        count['matrix_candidates'] += len(opposers)
        count['native_candidates'] += len(native)
        real = measured.at[mid, 'precursor_mz']
        donor = min((other for other in measured.index if other != mid),
                    key=lambda other: (abs(measured.at[other, 'precursor_mz'] - real), other))
        competitors = [*native.values(), *opposers.values()]
        for r in competitors:
            for energy in ENERGIES:
                pair = (r['smiles'], energy)
                if pair not in prior and pair not in pairs:
                    pairs[pair] = f'P{len(pairs):05d}_{energy}'
        windows.append(dict(molecule_id=mid, formula=anchor, donor=donor, candidates=competitors))
    jobs = pd.DataFrame([(token, s, '[M-H]-', e, 'HCD') for (s, e), token in pairs.items()],
                        columns=['Name', 'SMILES', 'Precursor_type', 'CE', 'Instrument_type'])
    write_locked(out / 'jobs.csv', jobs.to_csv(index=False, lineterminator='\n').encode('utf-8'))
    freeze = dict(inputs=digests, jobs_sha256=digest(out / 'jobs.csv'), panel=panel, queries=len(base),
                  n_negative=len(measured), matrix_incoming=len(generated), windows=windows,
                  fresh_simulations=len(jobs), coverage=count)
    lock_json(out / 'frozen_input.json', freeze)
    print(panel, dict(count), 'fresh structure-energies', len(jobs), flush=True)


def check(panel, out):
    q, base, matrix, hashes = evidence(panel)
    lock = json.loads((out / 'frozen_input.json').read_bytes())
    if lock['inputs'] != hashes or lock['jobs_sha256'] != digest(out / 'jobs.csv'):
        raise ValueError('Frozen input changed')
    return q, base, matrix, lock


def infer(panel, out):
    _, _, _, frozen = check(panel, out)
    if not frozen['fresh_simulations']:
        return
    artifact = json.loads(RECEIPT.read_bytes())
    assert all(digest(UPSTREAM / name) == sha for name, sha in artifact['files'].items())
    mgf = out / 'fiora.mgf'
    if mgf.is_file():
        raise ValueError('Immutable simulated spectra already exist')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [UPSTREAM, HERE.parent / 'site'])),
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    start = perf_counter()
    subprocess.run([sys.executable, '-Bu', '-m', 'fiora.cli.predict', '-i', str(out / 'jobs.csv'),
                    '-o', str(mgf), '--model', str(MODEL), '--dev', 'cpu'], env=env, check=True)
    lock_json(out / 'inference_receipt.json', dict(mgf_sha256=digest(mgf), model_sha256=digest(WEIGHTS),
              jobs_sha256=frozen['jobs_sha256'], seconds=perf_counter()-start))


def rank(panel, out):
    query, _, _, frozen = check(panel, out)
    predicted = cached_simulations()
    if frozen['fresh_simulations']:
        mgf_digest = digest(out / 'fiora.mgf')
        assert mgf_digest == json.loads((out / 'inference_receipt.json').read_bytes())['mgf_sha256']
        new = read_mgf(out / 'fiora.mgf')
        for token, s, _, e, _ in pd.read_csv(out / 'jobs.csv').itertuples(index=False):
            if token in new and len(new[token][0]):
                predicted[(s, int(e))] = new[token]
    else:
        mgf_digest = None
    measured = scans(query)
    decisions = []
    for row in frozen['windows']:
        mid = row['molecule_id']
        real, other = measured.loc[mid], measured.loc[row['donor']]
        measured_peaks = normalized(real.ms2_mzs, real.ms2_normalized_intensities, real.precursor_mz)
        moved = np.asarray(other.ms2_mzs) + real.precursor_mz - other.precursor_mz
        shuffled = normalized(moved, other.ms2_normalized_intensities, real.precursor_mz)
        scored = []
        for c in row['candidates']:
            sims = [predicted.get((c['smiles'], energy)) for energy in ENERGIES]
            scores = dict(real=[cosine(measured_peaks, s) if s else None for s in sims],
                          control=[cosine(shuffled, s) if s else None for s in sims])
            scored.append(dict(**c, cosines=scores))
        eligible = all(all(value is not None for value in s['cosines']['real']) for s in scored)
        proposals = {}
        for arm in ('real', 'control'):
            first = None
            if eligible:
                ordered = sorted([(float(np.mean(s['cosines'][arm])), s['source'], s['smiles'])
                                  for s in scored], reverse=True)
                if ordered[0][0] > ordered[1][0] and ordered[0][1] == 'matrix':
                    first = ordered[0][2]
            proposals[arm] = first
        decisions.append(dict(molecule_id=mid, donor=row['donor'], fully_scored=eligible,
                              proposals=proposals, candidates=scored))
    lock_json(out / 'predictions.json', dict(inputs_sha256=digest(out / 'frozen_input.json'),
              mgf_sha256=mgf_digest, decisions=decisions))
    print(panel, len(decisions), digest(out / 'predictions.json'), flush=True)


def evaluate(panel, out):
    q, base_path, matrix_path, frozen = check(panel, out)
    saved = json.loads((out / 'predictions.json').read_bytes())
    assert saved['inputs_sha256'] == digest(out / 'frozen_input.json')
    if saved['mgf_sha256']:
        assert saved['mgf_sha256'] == digest(out / 'fiora.mgf')
    labels = pd.read_json(PANELS[panel][1] / 'labels.json').set_index('molecule_id')
    qc_path = (PANELS[panel][1] / 'label_qc.json')
    excluded = set()
    if qc_path.is_file():
        qc = json.loads(qc_path.read_bytes())
        assert qc['blind_panel_sha256'] == digest(q)
        excluded = {x['molecule_id'] for x in qc['exclude_from_sensitivity']}
    official = scorer()
    key = lru_cache(maxsize=50000)(official['canonicalize_smiles_to_ik14'])
    composition = lru_cache(maxsize=50000)(official['heavy_atom_composition'])
    base = lists(base_path)
    negative = set(scans(q).index)
    matrix = pd.read_parquet(matrix_path, columns=['molecule_id', 'metric_key'])
    matrix_keys = matrix.groupby('molecule_id').metric_key.agg(set).to_dict()
    decisions = {r['molecule_id']: r for r in saved['decisions']}
    paired = []
    for mid, incumbent in base.items():
        gold = labels.at[mid, 'smiles']
        truth, comp = key(gold), composition(gold)
        assert truth == labels.at[mid, 'truth_metric_key']
        decision = decisions.get(mid, {})
        finished = dict(molecule_id=mid, source_qc=mid not in excluded, negative=mid in negative,
                        generated_exact=truth in matrix_keys.get(mid, set()),
                        scored_generated_exact=any(x['source'] == 'matrix' and x['metric_key'] == truth
                                                   for x in decision.get('candidates', [])))
        for arm in ('base', 'real', 'control'):
            proposal = decision.get('proposals', {}).get(arm)
            structures = incumbent[:24] + [proposal] if proposal else incumbent
            finished[arm] = next((rank for rank, s in enumerate(structures, 1)
                                  if composition(s) == comp and key(s) == truth), 0)
            if arm != 'base':
                finished[f'changed_{arm}'] = proposal is not None
        paired.append(finished)
    frame = pd.DataFrame(paired)
    frame.to_csv(out / 'paired.csv', index=False)
    results = {}
    for cohort, a in [('all', frame), ('negative', frame[frame.negative]), ('source_qc', frame[frame.source_qc]),
                      ('negative_source_qc', frame[frame.negative & frame.source_qc])]:
        incumbent_hit = a.base.gt(0)
        row = dict(n=len(a), base_hits=int(incumbent_hit.sum()), matrix_exact=int(a.generated_exact.sum()),
                   matrix_exact_base_misses=int((a.generated_exact & ~incumbent_hit).sum()),
                   eligible_exact_base_misses=int((a.scored_generated_exact & ~incumbent_hit).sum()))
        for arm in ('real', 'control'):
            hit = a[arm].gt(0)
            row[arm] = dict(changed=int(a[f'changed_{arm}'].sum()), rescued=int((~incumbent_hit & hit).sum()),
                            lost=int((incumbent_hit & ~hit).sum()),
                            delta_mrr=float((1/a[arm].replace(0, np.inf) - 1/a.base.replace(0, np.inf)).mean()))
        results[cohort] = row
    report = dict(frozen_output_sha256=digest(out / 'predictions.json'), coverage=frozen['coverage'],
                  fully_scored=sum(r['fully_scored'] for r in saved['decisions']), cohorts=results)
    lock_json(out / 'results.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('operation', choices=['prepare', 'infer', 'rank', 'evaluate'])
    args = parser.parse_args()
    dest = HERE / args.panel
    dest.mkdir(exist_ok=True)
    globals()[args.operation](args.panel, dest)
