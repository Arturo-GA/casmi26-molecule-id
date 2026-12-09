"""Cache frozen UltraMS CLS representations using standards and blinded spectra."""

from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / 'research_wide/leaders_1208/github_discussions/ultrams'
OUT = HERE / 'run'
WEIGHTS = '02c6883c934a8548603024ee50184b981335fbb988055dd56ee988711015c6f9'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
sys.path[:0] = [str(ROOT / 'exp47'), str(ASSETS / 'packages')]

from blind import PANELS, digest, dump, load
from core import ADDUCTS, identity, np, plain_key, pq
import torch
from ultrams import UltraMS


def eligible(mz, intensity, precursor):
    if precursor is None or not np.isfinite(precursor) or precursor <= 0:
        return 0
    mz, intensity = np.asarray(mz), np.asarray(intensity)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz >= 30) & (mz <= 2000) & (mz <= precursor - 0.5)
    return int(np.count_nonzero(valid))


def pack(name, mid, adduct, mz, intensity, precursor, smiles=None):
    return {'scan_id': name, 'key': mid, 'adduct': adduct, 'mz': mz, 'intensity': intensity,
            'precursor': precursor, 'smiles': smiles}


def train_rows():
    census = {row['query_raw_key']: row['truth_metric_key'] for row in
              pq.read_table(ROOT / 'external/train_overlap.parquet').to_pylist() if row['in_train_metric']}
    get_key = lru_cache(None)(plain_key)
    options = {}
    with (ROOT / 'external/nihnp_ms2.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row['adduct'] not in ADDUCTS:
                continue
            key = census.get(get_key(row['smiles']))
            if key is None:
                continue
            count = eligible(row['mz'], row['intensity'], row['precursor'])
            if count < 5:
                continue
            pair = key, row['adduct']
            preference = -count, sha256(row['source_id'].encode()).hexdigest()
            if pair not in options or preference < options[pair][0]:
                options[pair] = preference, row
    rows = []
    for (key, mode), (_, row) in sorted(options.items()):
        verified = identity(row['smiles'])
        assert verified and verified[0] == key
        rows.append(pack(row['source_id'], key, mode, row['mz'], row['intensity'], row['precursor'], verified[1]))
    assert sorted({r['key'] for r in rows}) == load(ROOT / 'exp47/run/train_keys.json')
    return rows


def queries(folder):
    columns = ['spectrum_id', 'molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(ROOT / folder / 'blind/casmi_blind_panel.parquet', columns=columns).to_pylist()
    return [pack(r['spectrum_id'], r['molecule_id'], r['adduct'], r['ms2_mzs'], r['ms2_normalized_intensities'], r['precursor_mz'])
            for r in rows if r['adduct'] in ADDUCTS and eligible(r['ms2_mzs'], r['ms2_normalized_intensities'], r['precursor_mz']) >= 5]


def prep(row, maximum):
    mz, intensity = np.asarray(row['mz'], dtype=np.float32), np.asarray(row['intensity'], dtype=np.float32)
    valid = (mz > 0) & np.isfinite(mz) & np.isfinite(intensity)
    mz, intensity = mz[valid], intensity[valid]
    if intensity.max() > 0:
        intensity = intensity / intensity.max()
    intensity = np.clip(intensity, 0., 1.)
    if len(mz) > maximum:
        select = np.sort(np.argsort(intensity)[-maximum:])
        mz, intensity = mz[select], intensity[select]
    order = np.argsort(mz)
    return np.column_stack((mz[order], intensity[order]))


def encode(model, rows):
    prepared = [prep(row, model.input_max_peaks) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prepared[i]))
    raw = np.empty((len(rows), 1024), dtype=np.float32)
    projected = np.empty_like(raw)
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            indices = order[start:start + 24]
            length = max(len(prepared[i]) for i in indices)
            mz_int = torch.zeros((len(indices), length, 2), dtype=torch.float32)
            mask = torch.zeros((len(indices), length), dtype=torch.long)
            prec = torch.tensor([rows[i]['precursor'] for i in indices], dtype=torch.float32)
            for offset, i in enumerate(indices):
                count = len(prepared[i])
                mz_int[offset, :count] = torch.from_numpy(prepared[i])
                mask[offset, :count] = 1
            _, cls = model.model.encode(mz_int, mask, prec)
            raw[indices] = torch.nn.functional.normalize(cls, dim=1).numpy()
            projected[indices] = torch.nn.functional.normalize(model.projection(cls), dim=1).numpy()
            if start % 480 == 0:
                print(f'Encoded {min(start + 24, len(rows))}/{len(rows)}', flush=True)
    assert np.isfinite(raw).all() and np.isfinite(projected).all()
    return raw, projected


def run():
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    checkpoint = ASSETS / 'contrastive_candidate_ranking.pt'
    assert digest(checkpoint) == WEIGHTS
    model = UltraMS.from_checkpoint(checkpoint, device='cpu').eval()
    load_seconds = perf_counter() - start
    prepared = {'train': train_rows(), **{name: queries(folder) for name, folder in PANELS.items()}}
    hashes = {}
    for name, rows in prepared.items():
        cache = OUT / f'{name}_cls.npz'
        index = OUT / f'{name}_cls_rows.json'
        raw, projected = encode(model, rows)
        np.savez(cache, raw=raw, projected=projected)
        dump(index, [{key: r[key] for key in ('scan_id', 'key', 'adduct', 'smiles')} for r in rows])
        hashes[name] = {'entries': len(rows), 'cache': digest(cache), 'index': digest(index)}
        print(name, hashes[name], flush=True)
    dump(OUT / 'embeddings_freeze.json', {'files': hashes, 'weights': WEIGHTS, 'total_seconds': perf_counter() - start,
          'load_seconds': load_seconds, 'protocol': digest(HERE / 'PROTOCOL.md'), 'extract': digest(HERE / 'extract.py')})


if __name__ == '__main__':
    run()
