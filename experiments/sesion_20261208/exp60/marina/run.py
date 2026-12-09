"""Score real and donor MS/MS with the verified MARINA fingerprint channel."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors
import torch

from download import ASSETS, HERE, ROOT
from model import digest, fingerprints, load_network, read, verified_sources


PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel', 'mfsa': 'exp29'}
ADDUCTS = {'[M+H]+': ('mass_spec', 1.007276466621), '[M-H]-': ('mass_spec_neg', -1.007276466621)}
EXP49 = ROOT / 'exp49'
EXTERNAL = ROOT / 'exp19/run/blind'
OUTPUT = HERE / 'results'
CACHE = HERE / 'external_cache.npz'
MW_SHA = '3242f1e80ea181f98c1a497403e94921ff517394f8a17adb05b9afdc9de16988'
EPS = 1e-10


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def load_panels():
    for panel, folder in PANELS.items():
        spectra = ROOT / folder / 'blind/casmi_blind_panel.parquet'
        assert digest(spectra) == read(spectra.with_name('blind_manifest.json'))['sha256']
        fields = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
        rows = pd.read_parquet(spectra, columns=fields)
        ms, mass = {}, {}
        for mid, scans in rows.groupby('molecule_id'):
            selected, estimates = {}, []
            for row in scans.sort_values('spectrum_id').itertuples(index=False):
                if row.adduct not in ADDUCTS:
                    continue
                name, delta = ADDUCTS[row.adduct]
                if name in selected or not np.isfinite(row.precursor_mz) or row.precursor_mz - delta <= 50:
                    continue
                pairs = np.column_stack([row.ms2_mzs, row.ms2_normalized_intensities]).astype(np.float32)
                valid = np.isfinite(pairs).all(1) & (pairs > 0).all(1)
                if valid.any():
                    selected[name] = (row.spectrum_id, pairs[valid])
                    estimates.append(row.precursor_mz - delta)
            if selected:
                ms[mid] = selected
                mass[mid] = float(np.median(estimates))
        yield panel, spectra, ms, mass


def donor_pairs(views, mass):
    cohorts = defaultdict(list)
    for mid, modalities in views.items():
        cohorts[tuple(sorted(modalities))].append(mid)
    donors = {}
    for members in cohorts.values():
        for mid in members:
            choices = [(abs(mass[mid] - mass[other]), other) for other in members if .03 <= abs(mass[mid] - mass[other]) <= 10.]
            if choices:
                donors[mid] = min(choices)[1]
    return donors


def inference(views, device):
    model, normalize = load_network(device)
    fingerprints = {}
    with torch.inference_mode():
        for mid, modalities in sorted(views.items()):
            batch = {name: normalize(torch.tensor(modalities[name][1], device=device)).unsqueeze(0)
                     for name in ('mass_spec', 'mass_spec_neg') if name in modalities}
            assert all(tensor.shape[1] > 0 for tensor in batch.values())
            probability = torch.sigmoid(model(batch))[0].cpu().numpy()
            assert probability.shape == (16_384,) and np.isfinite(probability).all()
            fingerprints[mid] = probability / np.linalg.norm(probability)
    if device.startswith('cuda'):
        print('MARINA GPU peak bytes', torch.cuda.max_memory_allocated(), flush=True)
        del model
        torch.cuda.empty_cache()
    return fingerprints


class Banks:
    def __init__(self):
        assert digest(ASSETS / 'mw_index.json') == MW_SHA
        self.mass = np.array(read(ASSETS / 'mw_index.json'), dtype=float)
        table = pd.read_parquet(ASSETS / 'retrieval.parquet', columns=['idx', 'smiles'])
        assert np.array_equal(table.idx.to_numpy(), np.arange(len(table)))
        self.smiles = table.smiles.to_numpy()
        assert len(self.smiles) == len(self.mass) == 531_927
        self.store = torch.load(ASSETS / 'rankingset.pt', map_location='cpu', weights_only=True, mmap=True)
        assert self.store.layout == torch.sparse_csr and tuple(self.store.shape) == (len(self.smiles), 16_384)
        self.offsets = self.store.crow_indices().numpy()
        self.columns = self.store.col_indices().numpy()
        self.values = self.store.values().numpy()
        self.order = np.argsort(self.mass, kind='stable')
        self.sorted_mass = self.mass[self.order]
        self.exact = dict(zip(self.smiles, range(len(self.smiles)), strict=True))
        assert len(self.exact) == len(self.smiles)
        self.canonical, self.features = fingerprints()
        self.cached = {}
        if CACHE.exists():
            with np.load(CACHE, allow_pickle=False) as archive:
                assert archive['vocab_sha'].item() == digest(ASSETS / 'bitinfo_to_idx.pkl')
                assert archive['rdkit'].item() == rdBase.rdkitVersion
                ptr = archive['ptr']
                indices = archive['columns']
                self.cached = {smiles: indices[ptr[i]:ptr[i + 1]].astype(np.int64)
                               for i, smiles in enumerate(archive['smiles'])}
        for idx in np.random.default_rng(60).choice(len(self.smiles), 64, replace=False):
            mol = Chem.MolFromSmiles(self.smiles[idx])
            assert mol is not None and abs(Descriptors.ExactMolWt(mol) - self.mass[idx]) < 1e-5
            const_cols, const_values = self.row(idx)
            assert np.array_equal(self.features(self.smiles[idx]), const_cols)
            assert np.isclose(np.linalg.norm(const_values), 1, atol=1e-6)

    def row(self, idx):
        selected = slice(self.offsets[idx], self.offsets[idx+1])
        return self.columns[selected], self.values[selected]

    def window(self, target):
        low, high = self.sorted_mass.searchsorted([target * (1-1e-5), target * (1+1e-5)])
        return self.order[low:high]

    @lru_cache(None)
    def external_columns(self, smiles):
        stock = self.exact.get(smiles)
        if stock is None:
            stock = self.exact.get(self.canonical(smiles))
        if stock is not None:
            return self.row(stock)
        columns = self.cached.get(smiles)
        if columns is None:
            columns = self.features(smiles)
        weights = np.full(len(columns), 1 / np.sqrt(len(columns)), dtype=np.float32) if len(columns) else None
        return columns, weights


def baseline(panel, key):
    if panel == 'mfsa':
        folder = ROOT / 'exp29/local_control'
        path = folder / 'full1_pool_top25.csv'
        receipt = folder / 'full1_freeze.json'
        assert digest(path) == read(receipt)['artifacts'][path.name]
    else:
        path = ROOT / f'exp19/competition_candidate/parity/{panel}_head_tail.csv'
        receipt = ROOT / f'exp23/{panel}_official.json'
        assert digest(path) == read(receipt)['policies']['ice_tail']['lists_sha256']
    source = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    original = {mid: s.split(';') if s else [] for mid, s in source.items()}
    if panel == 'mfsa':
        identity = {mid: [key(s) for s in options] for mid, options in original.items()}
        paths = [path, receipt]
    else:
        cached = EXP49 / f'wide/{panel}_lists.json'
        check = EXP49 / 'wide/feature_freeze.json'
        assert digest(cached) == read(check)['panels'][panel]['lists']
        identity = read(cached)
        paths = [path, receipt, cached, check]
    assert original.keys() == identity.keys() and all(len(original[k]) == len(identity[k]) <= 25 for k in original)
    return original, identity, paths


def native_external(panel):
    paths, panels = [], []
    if panel == 'mfsa':
        src = ROOT / 'exp29/exp19_full/fresh.parquet'
        receipt = src.with_name('freeze.json')
        assert digest(src) == read(receipt)['artifacts'][src.name]
        paths.extend((src, receipt))
        panels.append(pd.read_parquet(src))
    else:
        receipt = EXP49 / 'wide/feature_freeze.json'
        pin = read(receipt)['panels'][panel]['inputs']
        for filename in ('fresh_ranked.parquet', 'isdb_ranked.parquet'):
            path = EXTERNAL / panel / filename
            assert digest(path) == pin[path.relative_to(ROOT).as_posix()]
            paths.append(path)
            panels.append(pd.read_parquet(path))
        paths.append(receipt)
    columns = ['molecule_id', 'metric_key', 'smiles', 'rank_high', 'score']
    frame = pd.concat([x[columns] for x in panels], ignore_index=True)
    frame = frame.loc[frame.rank_high.le(25) & frame.score.gt(0)]
    rows = defaultdict(dict)
    for mid, identity, smiles, *_ in frame.sort_values('smiles').itertuples(index=False, name=None):
        rows[mid].setdefault(identity, smiles)
    if panel != 'mfsa':
        ranking = HERE / 'dreams' / f'{panel}.parquet'
        record = ranking.with_name('manifest.json')
        source = EXP49 / f'dreams_wide_{panel}.parquet'
        expected = read(record)['report'][panel]
        assert digest(ranking) == expected['output_sha256'] and digest(source) == expected['existing_ranks_sha256']
        paths.extend((ranking, record, source))
        ranked = pd.read_parquet(ranking, columns=['molecule_id', 'metric_key', 'smiles'])
        for mid, identity, smiles in ranked.itertuples(index=False, name=None):
            rows[mid].setdefault(identity, smiles)
    return rows, paths


def rank_one(scores, original, keys, external, bank, target, key):
    scored = []
    for idx in bank.window(target):
        idx = int(idx)
        cols, weights = bank.row(idx)
        if len(cols):
            scored.append((float(scores[cols] @ weights), bank.smiles[idx], None))
    external_score = {}
    representatives = {**external, **dict(zip(keys, original, strict=True))}
    for identity in sorted(k for k in representatives if k):
        smiles = representatives[identity]
        cols, weights = bank.external_columns(smiles)
        if weights is not None:
            value = float(scores[cols] @ weights)
            external_score[identity] = value
            scored.append((value, smiles, identity))
    top, unique = [], set()
    base_set = set(keys)
    novel = []
    tail = external_score.get(keys[24]) if len(keys) == 25 else -np.inf
    best_new = None
    for value, smiles, identity in sorted(scored, key=lambda r: (-r[0], r[1])):
        if len(top) >= 25 and best_new is not None and value < best_new - EPS:
            break
        identity = identity if identity else key(smiles)
        if identity is None or identity in unique:
            continue
        unique.add(identity)
        if len(top) < 25:
            top.append({'metric_key': identity, 'smiles': smiles, 'cosine': value})
        if identity not in base_set and (best_new is None or value >= best_new - EPS):
            if best_new is None:
                best_new = value
            novel.append({'metric_key': identity, 'smiles': smiles, 'cosine': value})
    added = novel[0] if len(novel) == 1 and tail is not None and novel[0]['cosine'] > tail + EPS else None
    return {'top25': top, 'added': added, 'n_novel_tied': len(novel),
            'tail_cosine': tail if tail is not None and np.isfinite(tail) else None}


def predict(key, device):
    OUTPUT.mkdir(exist_ok=True)
    manifest = verified_sources()
    panels = list(load_panels())
    assert sum(len(view) for _, _, view, _ in panels) > 300
    all_views = {mid: value for _, _, views, _ in panels for mid, value in views.items()}
    assert len(all_views) == sum(len(views) for _, _, views, _ in panels)
    probability = inference(all_views, device)
    fp_path = OUTPUT / 'query_fingerprints.npz'
    np.savez(fp_path, ids=np.array(list(probability)), unit_probability=np.stack(list(probability.values())))
    print('Fingerprints ready', len(probability), flush=True)
    bank = Banks()
    outputs, inputs = {}, [ASSETS / 'manifest.json', ASSETS / 'mw_index.json']
    if CACHE.exists():
        inputs.append(CACHE)
    for panel, path, views, mass in panels:
        original, identities, baseline_paths = baseline(panel, key)
        extras, bank_paths = native_external(panel)
        donors = donor_pairs(views, mass)
        assert set(views) <= set(original)
        inputs.extend((path, *baseline_paths, *bank_paths))
        queries = {}
        for mid, smiles in original.items():
            evidence = extras.get(mid, {})
            record = {'mass': mass.get(mid), 'spectra': {a: s for a, (s, _) in views.get(mid, {}).items()},
                      'donor': donors.get(mid), 'original': smiles, 'keys': identities[mid],
                      'catalogue_rows': len(bank.window(mass[mid])) if mid in mass else 0, 'external_keys': len(evidence),
                      'real': None, 'donor_ranking': None}
            if mid in probability:
                record['real'] = rank_one(probability[mid], smiles, identities[mid], evidence, bank, mass[mid], key)
            if mid in donors:
                record['donor_ranking'] = rank_one(probability[donors[mid]], smiles, identities[mid], evidence, bank, mass[mid], key)
            queries[mid] = record
        output = OUTPUT / f'{panel}_blind.json'
        save(output, {'queries': queries, 'unmapped_dreams_rows': 0})
        outputs[output.name] = digest(output)
        print(panel, 'queries graded', len(views), 'donor', len(donors), flush=True)
    save(OUTPUT / 'freeze.json', {'protocol': digest(HERE / 'PROTOCOL.md'), 'code': digest(Path(__file__)),
                                  'model_adapter': digest(HERE / 'model.py'), 'device': device,
                                  'input': {file.relative_to(ROOT).as_posix(): digest(file) for file in inputs},
                                  'output': {fp_path.name: digest(fp_path), **outputs},
                                  'source_assets': manifest['sources'], 'fingerprint_parity_sample': 64})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    torch.set_num_threads(3)
    assert rdBase.rdkitVersion == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    predict(lru_cache(None)(metric_key), args.device)
