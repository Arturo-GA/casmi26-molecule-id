"""Select a frozen UltraMS representation on NIHNP, then rank blind windows."""

import argparse
from collections import defaultdict
from time import perf_counter

from extract import ASSETS, HERE, OUT, ROOT, WEIGHTS, np
from blind import (PANELS, STATUSES, digest, dump, load, read_panel, registered_inputs as exp47_inputs,
                   unique, winner)
from core import coefficients, fingerprints, folds_for, mean_rank, permute_labels, properties, rank_stats


CONFIGS = [(representation, strength) for representation in ('raw', 'projected') for strength in (.1, 1.)]


def inputs_hashes():
    inputs = exp47_inputs()
    for path in (HERE / 'PROTOCOL.md', HERE / 'extract.py', HERE / 'score.py', HERE / 'evaluate_ultrams.py',
                 ASSETS / 'wheels_manifest.json', ASSETS / 'benchmark_assets.json'):
        inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    for name in ('embeddings_freeze.json', 'windows_freeze.json'):
        path = OUT / name
        inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    return inputs


def build_windows():
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    frozen = {'exp42': load(ROOT / 'exp42/ice/inputs_freeze.json'), 'exp36': load(ROOT / 'exp36/freeze.json')}
    source = exp47_inputs()
    hashes = {}
    for name, folder in PANELS.items():
        rows, catalogue, prior = read_panel(name, folder, frozen)
        for row in rows.values():
            row['mode'] = sorted(row['mode'])
        target = OUT / f'{name}_windows.json'
        dump(target, {'rows': rows, 'catalogue': catalogue, 'metadata': prior})
        hashes[name] = digest(target)
        print(f'{name}: {len(catalogue)} candidate keys', flush=True)
    assert exp47_inputs() == source
    dump(OUT / 'windows_freeze.json', {'panels': hashes, 'source': source, 'runtime_seconds': perf_counter() - started})


def ridge(examples, targets, strength):
    features_mean = examples.mean(axis=0)
    target_mean = targets.mean(axis=0)
    centered = examples - features_mean
    weights = coefficients(centered.T @ centered, centered.T @ (targets - target_mean), strength)
    return weights, target_mean - features_mean @ weights


def infer(fit, x):
    weights, offset = fit
    return (x @ weights + offset).clip(0, 1)


def tanimoto_for_pairs(probabilities, candidates):
    products = np.einsum('qi,qki->qk', probabilities, candidates)
    denominator = probabilities.sum(axis=1, keepdims=True) + candidates.sum(axis=2) - products
    return products / np.maximum(denominator, 1e-8)


def read_features(name, receipt):
    feature = OUT / f'{name}_cls.npz'
    index = OUT / f'{name}_cls_rows.json'
    assert digest(feature) == receipt[name]['cache'] and digest(index) == receipt[name]['index']
    return load(index), dict(np.load(feature, allow_pickle=False))


def make_training(receipt):
    rows, feature = read_features('train', receipt)
    structures = {r['key']: r['smiles'] for r in rows}
    known = sorted(structures)
    descriptor = {k: properties(structures[k]) for k in known}
    folds = dict(zip(known, folds_for([descriptor[k][1] for k in known])))
    training = {}
    for mode in sorted({row['adduct'] for row in rows}):
        selected = [i for i, r in enumerate(rows) if r['adduct'] == mode]
        ids = [rows[i]['key'] for i in selected]
        training[mode] = {'feature': {r: values[selected] for r, values in feature.items()},
                          'fp': np.array([descriptor[k][2] for k in ids], dtype=np.float32),
                          'folds': np.array([folds[k] for k in ids]), 'masses': np.array([descriptor[k][0] for k in ids])}
    return training, known


def validation(training):
    pooled, reports = defaultdict(list), {}
    for mode, data in training.items():
        few = defaultdict(list)
        for split in range(4):
            held = np.where(data['folds'] == split)[0]
            fit = np.where(data['folds'] != split)[0]
            masses = data['masses']
            distance = np.abs(masses[held, None] - masses[None, held])
            np.fill_diagonal(distance, np.inf)
            pool = np.column_stack((held, held[np.argsort(distance, axis=1, kind='stable')[:, :24]]))
            candidates = data['fp'][pool]
            targets = data['fp'][fit]
            permuted = targets[permute_labels(masses[fit])]
            for representation, regularization in CONFIGS:
                features = data['feature'][representation]
                train_x, test_x = features[fit], features[held]
                k = f'{representation}_{regularization}'
                for arm, label in [('real', targets), ('permuted', permuted)]:
                    probabilities = infer(ridge(train_x, label, regularization), test_x)
                    scores = tanimoto_for_pairs(probabilities, candidates)
                    few[f'{arm}_{k}'].extend(mean_rank(r, 0) for r in scores)
                if regularization == 1.:
                    nearest = (test_x @ train_x.T).argmax(axis=1)
                    scores = tanimoto_for_pairs(targets[nearest], candidates)
                    few[f'nearest_{representation}'].extend(mean_rank(r, 0) for r in scores)
        for arm, rows in few.items():
            pooled[arm].extend(rows)
        reports[mode] = {arm: rank_stats(rows) for arm, rows in few.items()}
    estimates = {arm: rank_stats(rows) for arm, rows in pooled.items()}
    selected = max(CONFIGS, key=lambda cfg: (estimates[f'real_{cfg[0]}_{cfg[1]}']['mrr_at25'], cfg[1], cfg[0] == 'projected'))
    return estimates, reports, selected


def fit_final(training, choice):
    rep, regularization = choice
    output = {}
    for index, (mode, data) in enumerate(training.items()):
        x, y = data['feature'][rep], data['fp']
        permutation = permute_labels(data['masses'])
        real = ridge(x, y, regularization)
        negative = ridge(x, y[permutation], regularization)
        path = OUT / f'polarity_{index}_head.npz'
        np.savez(path, weights=real[0], offset=real[1], permuted_weights=negative[0], permuted_offset=negative[1])
        output[mode] = {'real': real, 'permuted': negative, 'x': x, 'y': y, 'sha': digest(path)}
    return output


def score_panel(windows, model, examples, features):
    rows = windows['rows']
    catalogue = windows['catalogue']
    key_seq = sorted(catalogue)
    fp_array = fingerprints([catalogue[key] for key in key_seq])
    fp_by_key = dict(zip(key_seq, fp_array, strict=True))
    per_mode = defaultdict(dict)
    for mode, fits in model.items():
        scan_idx = [i for i, row in enumerate(examples) if row['adduct'] == mode]
        x = features[scan_idx]
        query_nearest = x @ fits['x'].T
        nearest_i = query_nearest.argmax(axis=1)
        decoded = {'real': infer(fits['real'], x), 'permuted': infer(fits['permuted'], x), 'nearest': fits['y'][nearest_i]}
        per_query = defaultdict(list)
        for pos, i in enumerate(scan_idx):
            per_query[examples[i]['key']].append(pos)
        for mid, positions in per_query.items():
            per_mode[mid][mode] = {**{arm: vectors[positions].mean(axis=0) for arm, vectors in decoded.items()},
                                  'similarity': float(query_nearest[positions].max())}
    results = {}
    for mid, row in rows.items():
        base = row['base']
        universe = base + row['exp38'] + row['exp36']
        keys = unique(universe)
        local_features = per_mode[mid]
        donor = row['donor']
        assert sorted(local_features) == row['mode']
        arms = {}
        for arm in STATUSES:
            refs = per_mode[donor] if arm == 'donor' and donor else local_features if arm != 'donor' else {}
            similarity = max((values['similarity'] for values in refs.values()), default=0.)
            scores = {}
            if refs and keys:
                candidates = np.stack([fp_by_key[key] for key in keys])
                feed = 'real' if arm == 'donor' else arm
                values = np.stack([v[feed] for v in refs.values()])
                mult = tanimoto_for_pairs(values, np.broadcast_to(candidates, (len(values), *candidates.shape)))
                scores = dict(zip(keys, mult.mean(axis=0).tolist(), strict=True))
            candidate = winner(universe, scores, similarity)
            arms[arm] = {'scores': scores, 'top10_promotion': winner(base[:10], scores, similarity),
                         'tail_insertion': candidate if candidate not in base else None, 'max_spectral_similarity': similarity}
        results[mid] = {'arms': arms, 'base': base, 'exp38': row['exp38'], 'exp36': row['exp36'],
                        'modes': row['mode'], 'donor_id': donor}
    return results


def run():
    start = perf_counter()
    inputs = inputs_hashes()
    dump(OUT / 'inputs_freeze.json', inputs)
    ref = load(OUT / 'embeddings_freeze.json')
    assert ref['weights'] == WEIGHTS and ref['extract'] == digest(HERE / 'extract.py') and ref['protocol'] == digest(HERE / 'PROTOCOL.md')
    windows_ref = load(OUT / 'windows_freeze.json')
    assert exp47_inputs() == windows_ref['source']
    training, known = make_training(ref['files'])
    validation_cache = OUT / 'validation_cache.json'
    cached = load(validation_cache) if validation_cache.exists() else {}
    if cached.get('embeddings_freeze') == digest(OUT / 'embeddings_freeze.json') and cached.get('score_sha256') == digest(HERE / 'score.py'):
        pooled, modes, choice = cached['pooled'], cached['by_mode'], cached['choice']
    else:
        pooled, modes, choice = validation(training)
    print('Validation', pooled, 'choice', choice, flush=True)
    dump(OUT / 'validation.json', {'pooled': pooled, 'by_mode': modes, 'choice': choice})
    dump(OUT / 'train_keys.json', known)
    models = fit_final(training, choice)
    report = {}
    for name in PANELS:
        windows_path = OUT / f'{name}_windows.json'
        assert digest(windows_path) == windows_ref['panels'][name]
        windows = load(windows_path)
        examples, feature = read_features(name, ref['files'])
        results = score_panel(windows, models, examples, feature[choice[0]])
        destination = OUT / f'{name}_blind.json'
        dump(destination, results)
        report[name] = {**windows['metadata'], 'scored': sum(bool(r['arms']['real']['scores']) for r in results.values()),
                        'candidate_identities': len(windows['catalogue']), 'output_sha256': digest(destination)}
        print(name, report[name], flush=True)
    assert inputs_hashes() == inputs
    dump(OUT / 'prediction_freeze.json', {'input_sha256': digest(OUT / 'inputs_freeze.json'), 'panels': report,
          'train_keys_sha256': digest(OUT / 'train_keys.json'), 'validation_sha256': digest(OUT / 'validation.json'),
          'heads': {mode: model['sha'] for mode, model in models.items()}, 'runtime_seconds': round(perf_counter() - start, 3)})


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    stage = args.add_mutually_exclusive_group()
    stage.add_argument('--windows-only', action='store_true')
    stage.add_argument('--validation-only', action='store_true')
    selected = args.parse_args()
    if selected.windows_only:
        build_windows()
    elif selected.validation_only:
        ref = load(OUT / 'embeddings_freeze.json')
        training, _ = make_training(ref['files'])
        pooled, modes, choice = validation(training)
        provisional = OUT / 'validation_cache.partial'
        dump(provisional, {'pooled': pooled, 'by_mode': modes, 'choice': choice,
             'embeddings_freeze': digest(OUT / 'embeddings_freeze.json'), 'score_sha256': digest(HERE / 'score.py')})
        provisional.replace(OUT / 'validation_cache.json')
        print('Validation', pooled, 'choice', choice, flush=True)
    else:
        run()
