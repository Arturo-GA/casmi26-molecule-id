"""Train IOKR on NIHNP, validate by scaffold, and freeze external predictions."""

from collections import defaultdict
import csv
from hashlib import file_digest
import json
from math import log
from time import perf_counter

from core import (ADDUCTS, EPS, HERE, LAMBDAS, ROOT, centroid, coefficients, fingerprints,
                  grouped_validation, identity, load_train, np, permute_labels, pq, rank_stats,
                  spectrum, tanimoto_squared, vstack)


PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel', 'mfsa': 'exp29'}
BASELINES = {'rypar': 'exp03/base531/results', 'ciead': 'exp03/base531/ciead/results', 'myco': 'exp07/base531/results'}
STATUSES = ('real', 'permuted', 'donor', 'nearest')
OUT = HERE / 'run'


def load(path):
    return json.loads(path.read_bytes())


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def registered_inputs():
    fixed = [HERE / name for name in ('PROTOCOL.md', 'core.py', 'blind.py', 'evaluate.py')]
    fixed.extend(ROOT / name for name in ('external/nihnp_ms2.jsonl', 'external/train_overlap.parquet',
                                         'exp09/runtime/metric_key.py', 'exp36/freeze.json', 'exp42/ice/inputs_freeze.json'))
    for name, folder in PANELS.items():
        fixed += [ROOT / folder / 'blind/casmi_blind_panel.parquet', ROOT / 'exp42/ice' / f'{name}_groups.jsonl']
        if name in BASELINES:
            replay = ROOT / BASELINES[name]
            fixed += [replay / 'replay_ranked.csv', replay / 'replay_audit.json', ROOT / 'exp36' / f'{name}_blind.json']
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in fixed}


def read_panel(name, folder, frozen):
    blind_path = ROOT / folder / 'blind/casmi_blind_panel.parquet'
    columns = ['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    scans = pq.read_table(blind_path, columns=columns).to_pylist()
    views, masses, view_counts = defaultdict(lambda: defaultdict(list)), defaultdict(list), defaultdict(int)
    for row in scans:
        mid, adduct = row['molecule_id'], row['adduct']
        views[mid]
        if adduct not in ADDUCTS:
            continue
        precursor = row['precursor_mz']
        vector = spectrum(precursor, row['ms2_mzs'], row['ms2_normalized_intensities'])
        if vector is not None:
            views[mid][adduct].append(vector)
            masses[mid].append(precursor - ADDUCTS[adduct])
            view_counts[mid] += 1
    masses = {mid: float(np.median(mz)) for mid, mz in masses.items()}
    cfg = {'hashes': {'blind': digest(blind_path)}, 'queries': len(views),
           'views': len(scans), 'usable_views': sum(view_counts.values())}
    baselines = {}
    if name in BASELINES:
        replay = ROOT / BASELINES[name]
        path = replay / 'replay_ranked.csv'
        receipt = load(replay / 'replay_audit.json')
        assert digest(path) == receipt['final_sha'] and cfg['hashes']['blind'] == receipt['query_sha']
        with path.open(encoding='utf-8-sig', newline='') as handle:
            baselines = {row['molecule_id']: [s for s in row['smiles'].split(';') if s] for row in csv.DictReader(handle)}
        assert set(views) == set(baselines)
        cfg['hashes']['baseline'] = receipt['final_sha']
    path38 = ROOT / 'exp42/ice' / f'{name}_groups.jsonl'
    assert digest(path38) == frozen['exp42']['panels'][name]['sha256']
    extras = {row['molecule_id']: [candidate['smiles'] for candidate in row['group']]
              for row in (json.loads(line) for line in path38.read_bytes().splitlines())}
    assert extras.keys() == views.keys()
    cfg['hashes']['exp42'] = digest(path38)
    extras36 = {}
    if name in BASELINES:
        path36 = ROOT / 'exp36' / f'{name}_blind.json'
        receipt = frozen['exp36']['panels'][name]
        assert cfg['hashes']['blind'] == receipt['input'] and digest(path36) == receipt['output']
        extras36 = {mid: row['real']['smiles'] for mid, row in load(path36).items() if row['real']}
        cfg['hashes']['exp36'] = receipt['output']
    queries, catalogue = {}, {}
    for mid, spectral_views in views.items():
        raw_sources = (baselines.get(mid, []), extras[mid], [extras36[mid]] if mid in extras36 else [])
        candidates = []
        for raw in raw_sources:
            keys = []
            for smiles in raw:
                parsed = identity(smiles)
                key = parsed[0] if parsed else None
                keys.append(key)
                if key is not None:
                    catalogue[key] = parsed[1]
            candidates.append(keys)
        groups = {adduct: centroid(rows) for adduct, rows in spectral_views.items()}
        queries[mid] = dict(mode=groups, mass=masses.get(mid), base=candidates[0], exp38=candidates[1], exp36=candidates[2])
    for mid, row in queries.items():
        choices = [(abs(log(other['mass'] / row['mass'])), key) for key, other in queries.items()
                   if key != mid and row['mass'] and other['mass'] and other['mode'].keys() == row['mode'].keys()
                   and abs(other['mass'] - row['mass']) >= 0.03]
        row['donor'] = min(choices)[1] if choices else None
    return queries, catalogue, cfg


def unique(keys):
    return list(dict.fromkeys(key for key in keys if key is not None))


def winner(keys, scores, similarity):
    if None in keys or len(keys) < 2 or not scores or similarity < 0.10:
        return None
    ordered = sorted((key for key in unique(keys)), key=lambda k: (-scores[k], k))
    if len(ordered) < 2 or scores[ordered[0]] - scores[ordered[1]] < 0.01 - EPS:
        return None
    return ordered[0]


def predict(queries, catalogue, models, regularization):
    keys = sorted(catalogue)
    key_pos = {key: index for index, key in enumerate(keys)}
    fp = fingerprints([catalogue[key] for key in keys])
    accum = defaultdict(lambda: defaultdict(list))
    similarities = defaultdict(list)
    for adduct, mode in models.items():
        ids = [mid for mid in queries if adduct in queries[mid]['mode']]
        if not ids:
            continue
        view_matrix = vstack([queries[mid]['mode'][adduct] for mid in ids])
        cross = (mode['matrix'] @ view_matrix.T).toarray()
        fit = coefficients(mode['gram'], cross, regularization)
        candidate_kernel = tanimoto_squared(fp, mode['morgan'])
        shuffled = permute_labels(mode['mass'])
        scores_real = candidate_kernel @ fit.astype(np.float32)
        scores_perm = candidate_kernel[:, shuffled] @ fit.astype(np.float32)
        nearest = cross.argmax(axis=0)
        qpos = {mid: index for index, mid in enumerate(ids)}
        for pos, mid in enumerate(ids):
            row = queries[mid]
            universe = unique(row['base'] + row['exp38'] + row['exp36'])
            if not universe:
                continue
            cand_pos = [key_pos[key] for key in universe]
            selected = {'real': scores_real[cand_pos, pos], 'permuted': scores_perm[cand_pos, pos],
                        'nearest': candidate_kernel[cand_pos, nearest[pos]]}
            if row['donor'] in qpos:
                donor_pos = qpos[row['donor']]
                selected['donor'] = scores_real[cand_pos, donor_pos]
            for arm, values in selected.items():
                accum[mid][arm].append(values.astype(np.float64))
            similarities[mid].append((float(cross[nearest[pos], pos]),
                                      float(cross[nearest[qpos[row['donor']]], qpos[row['donor']]]) if row['donor'] in qpos else 0.))
    output = {}
    for mid, row in queries.items():
        base = row['base']
        expanded = base + row['exp38'] + row['exp36']
        universe = unique(expanded)
        similarities_for_query = similarities[mid]
        max_own = max((own for own, _ in similarities_for_query), default=0.)
        max_donor = max((donor for _, donor in similarities_for_query), default=0.)
        arms = {}
        for arm in STATUSES:
            values = accum[mid][arm]
            scores = dict(zip(universe, np.mean(values, axis=0).tolist())) if values else {}
            near = max_donor if arm == 'donor' else max_own
            candidate = winner(expanded, scores, near)
            arms[arm] = {'scores': scores, 'top10_promotion': winner(base[:10], scores, near),
                         'tail_insertion': candidate if candidate not in base else None,
                         'max_spectral_similarity': near}
        output[mid] = {'arms': arms, 'base': base, 'exp38': row['exp38'], 'exp36': row['exp36'],
                       'modes': sorted(row['mode']), 'donor_id': row['donor']}
    return output


def run():
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    inputs = registered_inputs()
    dump(OUT / 'inputs_freeze.json', inputs)
    frozen = {'exp42': load(ROOT / 'exp42/ice/inputs_freeze.json'), 'exp36': load(ROOT / 'exp36/freeze.json')}
    models = load_train()
    cv, all_ranks, report = {}, defaultdict(list), {}
    for adduct, mode in models.items():
        print(f'NIHNP {adduct}: {len(mode["keys"])} structures, {mode["scans"]} scans', flush=True)
        gram, ranks, diagnostics = grouped_validation(mode)
        mode['gram'] = gram
        cv[adduct] = {'validation': {arm: rank_stats(values) for arm, values in ranks.items()},
                     'structures': len(mode['keys']), 'scans': mode['scans'], 'scaffolds': mode['scaffolds'], 'folds': diagnostics}
        for arm, values in ranks.items():
            all_ranks[arm].extend(values)
    pooled = {arm: rank_stats(values) for arm, values in all_ranks.items()}
    regularization = max(LAMBDAS, key=lambda value: (pooled[f'real_{value}']['mrr_at25'], value))
    print('Group CV:', pooled, 'selected', regularization, flush=True)
    dump(OUT / 'train_keys.json', sorted({key for mode in models.values() for key in mode['keys']}))
    dump(OUT / 'validation.json', {'by_mode': cv, 'pooled': pooled, 'selected_lambda': regularization})
    for name, folder in PANELS.items():
        queries, catalogue, cfg = read_panel(name, folder, frozen)
        results = predict(queries, catalogue, models, regularization)
        output = OUT / f'{name}_blind.json'
        dump(output, results)
        report[name] = {**cfg, 'scored': sum(bool(r['arms']['real']['scores']) for r in results.values()),
                        'candidate_identities': len(catalogue), 'output_sha256': digest(output)}
        print(name, report[name], flush=True)
    assert registered_inputs() == inputs
    dump(OUT / 'prediction_freeze.json', {'input_sha256': digest(OUT / 'inputs_freeze.json'), 'panels': report,
          'train_keys_sha256': digest(OUT / 'train_keys.json'), 'validation_sha256': digest(OUT / 'validation.json'),
          'runtime_seconds': round(perf_counter() - start, 3)})


if __name__ == '__main__':
    run()
