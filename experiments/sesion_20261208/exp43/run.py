"""Local replay of the audited parts of Exp493 DreaMS cell 44."""

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

import published_backbone as bb


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTEBOOK = ROOT / 'research_wide/public_1208/dreams/casmi26-exp493-v531-fclc-sdr-dreams.ipynb'
WEIGHTS = HERE / 'weights'
VECTORS = HERE / 'vectors'
POOL = WEIGHTS / 'pool_table.parquet'
MASSES = WEIGHTS / 'pool_masses.npy'
BACKBONE = WEIGHTS / 'ckpt/embedding_model.ckpt'
ADAPTER = WEIGHTS / 'runs/dreams__control/model.pt'
ISDB_DIR = ROOT / 'exp19/run/blind'
PARITY = ROOT / 'exp19/competition_candidate/parity'
sys.path.insert(0, str(ROOT / 'exp15'))
from audit_lists import METRIC, PANELS, scorer


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def cell44():
    tree = ast.parse(''.join(read(NOTEBOOK)['cells'][44]['source']))
    # Only the already inspected inference and ranking expressions are extracted.
    names = {'_Net', '_mlp', '_Adapter', '_encode', '_ce0', '_bnorm', '_neutral', '_fmass', '_window',
             '_EM', '_ADDUCTS', 'DREAMS_K', 'DREAMS_KC', 'DREAMS_W', 'DREAMS_TOPN', 'DREAMS_PPM', 'DREAMS_LAM'}
    statements = tree.body + next(i.body for i in tree.body if isinstance(i, ast.Try))
    selected = [n for n in statements if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names)
                or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names)]
    assert len(selected) == len(names)
    loop, = [n for n in statements if isinstance(n, ast.For) and ast.unparse(n.iter) == 'range(len(_new))']
    vars = {'np': np, 'pd': pd, 'torch': torch, '_re2': re, '_NB': 6, '_BW': 128}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(NOTEBOOK), 'exec'), vars)
    for key, value in {'DREAMS_K': 8.0, 'DREAMS_KC': 5.0, 'DREAMS_W': 0.7, 'DREAMS_TOPN': 25,
                       'DREAMS_PPM': 10.0, 'DREAMS_LAM': 0.1}.items():
        assert vars[key] == value
    return vars, compile(ast.Module(body=[loop], type_ignores=[]), str(NOTEBOOK), 'exec')


def source_verification(want_backbone=True):
    manifest = {name: (expected, int(bytes_)) for expected, bytes_, name in
                (line.split(maxsplit=2) for line in (VECTORS / 'SHA256SUMS').read_text().splitlines())}
    hashes = {}

    def verify(path, expected=None, size=None):
        known = hashes.get(str(path.relative_to(HERE)))
        h = known or digest(path)
        if expected is not None and h != expected:
            raise ValueError(f'Hash mismatch for {path.name} ({h})')
        if size is not None and path.stat().st_size != size:
            raise ValueError(f'Size mismatch for {path.name}')
        hashes[str(path.relative_to(HERE))] = h

    for name in ('mol_vectors.npy', 'mol_vectors.ids.txt', 'mol_vectors.meta.json', 'train_index.parquet',
                 'queries_dreams.parquet.meta.json', 'INPUTS-README.md'):
        verify(VECTORS / name, *manifest[name])
    sidecar = read(WEIGHTS / 'pool_masses.meta.json')
    verify(POOL, sidecar['pool_table_sha256'])
    verify(VECTORS / 'mol_vectors.npy', sidecar['mol_vectors_sha256'])
    ids = (VECTORS / 'mol_vectors.ids.txt').read_text().splitlines()
    keys = pd.read_parquet(POOL, columns=['key']).key.tolist()
    assert len(set(ids)) == len(ids) == sidecar['rows'] == len(keys) == 725567 and ids == keys
    key_bytes = '\n'.join(keys).encode()
    joined = sha256(key_bytes).hexdigest()
    assert joined == sidecar['key_sha']
    normalized_ids = sha256(key_bytes + b'\n').hexdigest()
    assert normalized_ids == read(VECTORS / 'mol_vectors.meta.json')['ids_sha256']
    assert normalized_ids == read(ADAPTER.with_name('run.json'))['molecules']['ids_sha256']
    assert np.load(MASSES, mmap_mode='r', allow_pickle=False).shape == (len(ids),)
    assert np.load(VECTORS / 'mol_vectors.npy', mmap_mode='r', allow_pickle=False).shape == (len(ids), 768)
    for file in (MASSES, WEIGHTS / 'pool_masses.meta.json', ADAPTER, ADAPTER.with_name('config.yaml'),
                 ADAPTER.with_name('run.json'), HERE / 'published_backbone.py', HERE / 'backbone_args.json'):
        verify(file)
    if want_backbone:
        verify(BACKBONE, '630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4', 1241290418)
    result = {'hashes': hashes, 'pool_row_count': len(ids), 'pool_index_join_sha256': joined,
              'pool_index_lf_final_newline_sha256': normalized_ids,
              'from_notebook_sha256': digest(NOTEBOOK), 'verified_official_backbone': want_backbone}
    save(HERE / ('sources.json' if want_backbone else 'vector_reconciliation.json'), result)
    print('Verified DreaMS source assets and ordered pool/vector IDs', flush=True)
    return result


def load_models(scope):
    args = bb.Namespace(**read(HERE / 'backbone_args.json'))
    args.dformat = bb.DataFormatA()
    # Use the official published hash and restrict all checkpoint globals to the documented set.
    expected = '630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4'
    assert BACKBONE.stat().st_size == 1241290418 and digest(BACKBONE) == expected
    from argparse import Namespace
    from pathlib import PurePosixPath
    safe = [(bb.DreaMS, 'msml.models.dreams.dreams.DreaMS'), (PurePosixPath, 'pathlib.PosixPath'), Namespace]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(BACKBONE, map_location='cpu', weights_only=True, mmap=True)
    state = ck['state_dict']
    net = bb.DreaMS(args, include_ssl_heads=True)
    net.load_state_dict({k[len('backbone.'):]: v for k, v in state.items() if k.startswith('backbone.')}, strict=True)
    head = (state['head.weight'], state['head.bias'])
    adapter_state = torch.load(ADAPTER, map_location='cpu', weights_only=True)['state']
    adapter = scope['_Adapter']()
    adapter.load_state_dict({k[len('adapter.'):]: v for k, v in adapter_state.items() if k.startswith('adapter.')}, strict=True)
    return net.eval(), head, adapter.eval()


def freeze_inputs(panel):
    folder, source = PANELS[panel]
    frozen = read(folder / 'replay_audit.json')
    base = folder / 'replay_ranked.csv'
    query = source / 'blind/casmi_blind_panel.parquet'
    assert digest(base) == frozen['final_sha'] and digest(query) == frozen['query_sha']
    spec = {'query': query, 'base': base, 'exp19': PARITY / f'{panel}_head_tail.csv',
            'isdb': ISDB_DIR / panel / 'isdb_ranked.parquet'}
    isdb = read(ISDB_DIR / 'prediction_freeze.json')['panels'][panel]['files']['isdb_ranked.parquet']
    assert digest(spec['isdb']) == isdb
    assert digest(spec['exp19']) == read(ROOT / 'exp23' / f'{panel}_official.json')['policies']['ice_tail']['lists_sha256']
    return spec


@torch.inference_mode()
def embed(scope, files, batch, one_panel=False):
    net, (weight, bias), adapter = load_models(scope)
    for panel, spec in files.items():
        scans = pd.read_parquet(spec['query'])
        spectra = [scope['_encode'](row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
                   for row in scans.itertuples(index=False)]
        indexes = [i for i, item in enumerate(spectra) if item is not None]
        positions = scans.iloc[indexes]
        inputs = torch.from_numpy(np.stack([spectra[i] for i in indexes]))
        energies = torch.tensor(positions.collision_energy_ev.map(scope['_ce0']).values, dtype=torch.float32)
        allowed = scope['_ADDUCTS']
        adducts = torch.tensor([allowed.index(a) if a in allowed else 18 for a in positions.adduct], dtype=torch.long)
        parts = []
        for start in range(0, len(inputs), batch):
            t = time.monotonic()
            span = slice(start, start + batch)
            encoded = (net(inputs[span])[:, 0, :] @ weight.T + bias).float()
            projected = adapter(encoded, energies[span], adducts[span]).float()
            parts.append(projected.numpy())
            if not start or len(parts) % 12 == 0:
                print(panel, 'CPU scans', min(start+batch, len(inputs)), '/', len(inputs),
                      'last batch seconds', round(time.monotonic()-t, 2), flush=True)
            if one_panel:
                return
        z = np.concatenate(parts, axis=0)
        assert np.isfinite(z).all()
        np.savez_compressed(HERE / f'{panel}_embeddings.npz', z=z, input_rows=np.array(indexes),
                            spectrum_ids=positions.spectrum_id.astype(str).to_numpy(dtype='str'),
                            source_sha256=digest(spec['query']))


def donor_pairs(masses):
    order = sorted(masses, key=lambda mid: (masses[mid], mid))
    limit = len(order) - 3 if len(order) % 2 else len(order)
    donor = {}
    for a, b in zip(order[:limit:2], order[1:limit:2], strict=True):
        donor[a] = b
        donor[b] = a
    if limit < len(order):
        a, b, c = order[limit:]
        donor.update({a: b, b: c, c: a})
    assert set(donor) == set(donor.values()) == set(masses)
    return donor


def pool_setup(scope):
    pool = pd.read_parquet(POOL, columns=['key', 'smiles'])
    smiles = pool.smiles.astype(str).to_numpy()
    look = {}
    for i, s in enumerate(smiles):
        look.setdefault(s, i)
    mass = np.load(MASSES, mmap_mode='r', allow_pickle=False)
    vectors = np.load(VECTORS / 'mol_vectors.npy', mmap_mode='r', allow_pickle=False)
    order = np.argsort(mass)
    scope.update(_smis=smiles, _lookup=look, _pmass=mass, _mv=vectors, _ord=order, _ms=mass[order])


def isdb_heads(path):
    rows = pd.read_parquet(path)
    return {mid: (part.iloc[0].metric_key, part.iloc[0].smiles) for mid, part in
            rows[rows.score.gt(0) & rows.rank_high.eq(1)].groupby('molecule_id') if len(part) == 1}


def one_head(old, proposal, key):
    if proposal is None:
        return old
    target, smile = proposal
    for current in old:
        if key(current) == target:
            smile = current
            break
    return ([smile] + [s for s in old if key(s) != target])[:25]


def prospective(base, grouped, scope, isdb, key):
    output = base.copy()
    info = {}
    for i, row in base.iterrows():
        mid = row.molecule_id
        current = [s.strip() for s in row.smiles.split(';') if s.strip()]
        window = scope['_window'](mid)
        if not current or not any(s in scope['_lookup'] for s in current) or mid not in grouped or not window:
            continue
        cos = scope['_bnorm'](np.asarray(scope['_mv'][window], dtype=np.float32)) @ grouped[mid] / 6
        neutral = scope['_nmm'].get(mid)
        if neutral is not None and np.isfinite(neutral) and neutral > 0:
            delta = abs(scope['_pmass'][window] - neutral) / neutral * 1e6
            cos = cos.astype(np.float64) + 0.1 * np.maximum(0, 1 - delta / 10)
        tied, best_score = set(), None
        for idx in np.argsort(-cos, kind='stable'):
            value = float(cos[idx])
            if best_score is not None and best_score - value > 1e-12:
                break
            identity = key(str(scope['_smis'][window[idx]]))
            if identity is not None:
                tied.add(identity)
                if best_score is None:
                    best_score = value
        top = next(iter(tied)) if len(tied) == 1 else None
        match = isdb.get(mid) if top and mid in isdb and isdb[mid][0] == top else None
        output.at[i, 'smiles'] = ';'.join(one_head(current, match, key))
        info[mid] = {'window': len(window), 'tied_metric_identities': len(tied), 'dreams_top1_key': top,
                     'isdb_top1_key': isdb[mid][0] if mid in isdb else None, 'agreement': bool(match)}
    return output, info


def predict(scope, loop, files, key):
    pool_setup(scope)
    out = {}
    for panel, spec in files.items():
        query = pd.read_parquet(spec['query'])
        base = pd.read_csv(spec['base'], keep_default_na=False, dtype=str)
        emb_path = HERE / f'{panel}_embeddings.npz'
        with np.load(emb_path, allow_pickle=False) as archive:
            assert archive['source_sha256'].item() == digest(spec['query'])
            scans = query.iloc[archive['input_rows']]
            assert scans.spectrum_id.astype(str).tolist() == archive['spectrum_ids'].tolist()
            z = scope['_bnorm'](archive['z'])
        positions = defaultdict(list)
        neutral = defaultdict(list)
        first = {}
        for i, r in enumerate(scans.itertuples(index=False)):
            mid = r.molecule_id
            nm = scope['_neutral'](float(r.precursor_mz), r.adduct)
            positions[mid].append(i)
            neutral[mid].append(nm if nm is not None else np.nan)
            if nm is not None and np.isfinite(nm):
                first.setdefault(mid, float(nm))
        original = {mid: scope['_bnorm'](z[rows].mean(0, keepdims=True))[0] for mid, rows in positions.items()}
        assert set(base.molecule_id) == set(original) == set(first)
        donors = donor_pairs(first)
        shifted = {mid: original[donor] for mid, donor in donors.items()}
        isdb = isdb_heads(spec['isdb'])
        scope.update(_qidx=positions, _neutm=neutral, _nmm=first)
        record = {mode: {} for mode in ('actual', 'donor')}
        for mode, groups in [('actual', original), ('donor', shifted)]:
            scope.update(_zmol=groups, _new=base.copy(), _rows_changed=0, _scored_rows=0, _hit=0, _miss=0)
            exec(loop, scope)
            rank_path = HERE / f'{panel}_published_{mode}.csv'
            scope['_new'].to_csv(rank_path, index=False, lineterminator='\n')
            record[mode].update(published=digest(rank_path), published_counts={k: scope[k] for k in
                                ('_rows_changed', '_scored_rows', '_hit', '_miss')})
            guarded, audit = prospective(base, groups, scope, isdb, key)
            head_path = HERE / f'{panel}_agreement_{mode}.csv'
            guard_path = HERE / f'{panel}_agreement_{mode}.json'
            guarded.to_csv(head_path, index=False, lineterminator='\n')
            save(guard_path, audit)
            record[mode].update(agreement=digest(head_path), agreement_audit=digest(guard_path))
        donor_path = HERE / f'{panel}_donors.json'
        save(donor_path, {mid: {'donor': donor, 'distance_da': abs(first[mid]-first[donor])} for mid, donor in donors.items()})
        out[panel] = {'arms': record, 'inputs': {k: digest(p) for k, p in spec.items()}, 'embed': digest(emb_path), 'donors': digest(donor_path)}
        print(panel, {k: v['published_counts'] for k, v in record.items()}, flush=True)
    save(HERE / 'predictions.json', {'code': digest(Path(__file__)), 'protocol': digest(HERE / 'PROTOCOL.md'),
                                     'sources': digest(HERE / 'sources.json'), 'panels': out})


def evaluate(files, key):
    receipt = read(HERE / 'predictions.json')
    assert receipt['code'] == digest(Path(__file__)) and receipt['protocol'] == digest(HERE / 'PROTOCOL.md')
    assert receipt['sources'] == digest(HERE / 'sources.json')
    assert digest(METRIC) == 'bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd'
    module = scorer()
    for f in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        module[f] = lru_cache(None)(module[f])
    train = pd.read_parquet(VECTORS / 'train_index.parquet', columns=['inchikey14'])
    trained_pool = set(train.inchikey14.dropna().astype(str))
    outcome = {}
    for panel, spec in files.items():
        proof = receipt['panels'][panel]
        assert all(digest(spec[k]) == h for k, h in proof['inputs'].items())
        labels = pd.read_json(PANELS[panel][1] / 'labels.json').set_index('molecule_id')

        def ranking(path):
            frame = pd.read_csv(path, keep_default_na=False, dtype=str).set_index('molecule_id')
            assert frame.index.is_unique and set(frame.index) == set(labels.index)
            return frame

        base = ranking(spec['base'])

        def score(frame, mids):
            return {mid: module['score'](labels.loc[[mid], ['smiles']].reset_index(), frame.loc[[mid]].reset_index(),
                                         'molecule_id') for mid in mids}

        original = score(base, labels.index)
        previous = score(ranking(spec['exp19']), labels.index)
        results = {'queries': len(labels), 'base_mrr': float(np.mean(list(original.values()))),
                   'exp19_mrr': float(np.mean(list(previous.values()))),
                   'full_official_train_index_overlaps': int(sum(bool({r.truth_metric_key, r.query_raw_key} & trained_pool)
                                                                 for r in labels.itertuples())), 'arms': {}}
        rows = []
        for name in ('published', 'agreement'):
            for mode in ('actual', 'donor'):
                path = HERE / f'{panel}_{name}_{mode}.csv'
                assert digest(path) == proof['arms'][mode][name]
                final = ranking(path)
                changed = labels.index[base.smiles.reindex(labels.index).ne(final.smiles.reindex(labels.index))]
                current = original | score(final, changed)
                rescued = [m for m in changed if original[m] == 0 < current[m]]
                lost = [m for m in changed if original[m] > 0 == current[m]]
                added = [m for m in rescued if previous[m] == 0]
                arm = f'{name}_{mode}'
                results['arms'][arm] = {'changes': len(changed), 'rescued': labels.loc[rescued].name.tolist(),
                                        'rescued_also_missing_in_exp19': labels.loc[added].name.tolist(),
                                        'lost': labels.loc[lost].name.tolist(),
                                        'leaders_gained': sum(original[m] < 1 == current[m] for m in changed),
                                        'leaders_lost': sum(original[m] == 1 > current[m] for m in changed),
                                        'delta_mrr': float(np.mean([current[m] - original[m] for m in labels.index])),
                                        'delta_mrr_vs_exp19': float(np.mean([current[m] - previous[m] for m in labels.index]))}
                rows.extend({'molecule_id': m, 'name': labels.at[m, 'name'], 'policy': arm, 'base_rr': original[m],
                             'exp19_rr': previous[m], 'updated_rr': current[m]} for m in labels.index)
        pd.DataFrame(rows).to_csv(HERE / f'{panel}_paired.csv', index=False)
        outcome[panel] = results
        print(panel, results, flush=True)
    save(HERE / 'results.json', {'metric_sha256': digest(METRIC), 'panels': outcome})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['vectors', 'verify', 'fixture', 'embed', 'predict', 'evaluate'])
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    scope, loop = cell44()
    if args.phase in {'vectors', 'verify'}:
        source_verification(args.phase == 'verify')
    else:
        files = {panel: freeze_inputs(panel) for panel in PANELS}
        if args.phase in {'fixture', 'embed'}:
            embed(scope, files, args.batch, one_panel=args.phase == 'fixture')
        elif args.phase == 'predict':
            predict(scope, loop, files, lru_cache(None)(metric_key))
        else:
            evaluate(files, lru_cache(None)(metric_key))
