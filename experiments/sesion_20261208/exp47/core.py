"""Explicit spectral and structural kernels for a new NIHNP IOKR fit."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix, diags, vstack


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_smiles, plain_key


ADDUCTS = {'[M+H]+': 1.007276466621, '[M-H]-': -1.007276466621}
STEP = 0.025
CHANNEL = 80_002
DIM = 2 * CHANNEL
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
LAMBDAS = (0.01, 0.10)
EPS = 1e-7


@lru_cache(60_000)
def identity(smiles):
    if not smiles or '.' in smiles:
        return None
    canonical = metric_smiles(smiles)
    if canonical is None:
        return None
    return plain_key(canonical), canonical


def properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    generic = MurckoScaffold.MakeScaffoldGeneric(scaffold if scaffold.GetNumAtoms() else mol)
    return round(Descriptors.ExactMolWt(mol), 7), Chem.MolToSmiles(generic), MORGAN.GetFingerprintAsNumPy(mol)


def fingerprints(smiles):
    return np.array([MORGAN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=np.float32)


def sparse_unit(mat):
    norm = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    return (diags(np.divide(1., norm, out=np.zeros_like(norm), where=norm > 0)) @ mat).tocsr()


def spectrum(precursor, mz, intensity):
    if precursor is None or not np.isfinite(precursor) or precursor <= 0:
        return None
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz >= 30) & (mz <= 2000) & (mz <= precursor - 0.5)
    mz, intensity = mz[valid], intensity[valid]
    if len(mz) < 5:
        return None
    best = np.lexsort((mz, -intensity))[:80]
    mz, intensity = mz[best], np.sqrt(intensity[best] / intensity[best].max())
    loss = precursor - mz
    vectors = []
    for channel, (values, amplitudes) in enumerate(((mz, intensity), (loss[loss <= 2000], intensity[loss <= 2000]))):
        stepped = values / STEP
        low = stepped.astype(np.int32)
        share = stepped - low
        bins = np.r_[low, low + 1] + channel * CHANNEL
        weights = np.r_[amplitudes * (1 - share), amplitudes * share]
        vec = csr_matrix((weights, bins, np.array([0, len(bins)])), shape=(1, DIM))
        vec.sum_duplicates()
        vec.eliminate_zeros()
        norm = np.linalg.norm(vec.data)
        if norm:
            vec.data /= norm
            vectors.append(vec)
    return sum(vectors) / np.sqrt(len(vectors))


def centroid(scans):
    unique = {(row.indices.tobytes(), np.round(row.data, 12).tobytes()): row for row in scans}
    return sparse_unit(sum(unique.values()))


def folds_for(scaffolds):
    groups = defaultdict(list)
    for row, s in enumerate(scaffolds):
        groups[s].append(row)
    counts = [0] * 4
    folds = np.empty(len(scaffolds), dtype=np.int32)
    for s, rows in sorted(groups.items(), key=lambda item: (-len(item[1]), sha256(('exp47-fold-v1|' + item[0]).encode()).hexdigest())):
        fold = min(range(4), key=lambda index: counts[index])
        folds[rows] = fold
        counts[fold] += len(rows)
    return folds


def tanimoto_squared(left, right):
    overlap = left @ right.T
    total = left.sum(axis=1)[:, None] + right.sum(axis=1)[None, :] - overlap
    quotient = np.divide(overlap, total, out=np.zeros_like(overlap), where=total > 0)
    return np.square(quotient)


def permute_labels(mass):
    ordered = np.argsort(mass, kind='stable')
    result = np.arange(len(mass))
    for start in range(0, len(ordered), 16):
        block = ordered[start:start + 16]
        result[block] = np.roll(block, len(block) // 2)
    return result


def coefficients(gram, cross, regularization):
    train = gram.copy()
    train.flat[::len(train) + 1] += regularization
    return cho_solve(cho_factor(train, overwrite_a=True, check_finite=False), cross, check_finite=False)


def mean_rank(values, index):
    truth = values[index]
    greater = np.count_nonzero(values > truth + EPS)
    ties = np.count_nonzero(np.abs(values - truth) <= EPS)
    return float(greater + (ties + 1) / 2.)


def load_train():
    membership = {row['query_raw_key']: row['truth_metric_key'] for row in
                  pq.read_table(ROOT / 'external/train_overlap.parquet').to_pylist() if row['in_train_metric']}
    scans, smiles = defaultdict(lambda: defaultdict(list)), {}
    with (ROOT / 'external/nihnp_ms2.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            adduct = row['adduct']
            if adduct not in ADDUCTS:
                continue
            key = membership.get(plain_key(row['smiles']))
            if key is None:
                continue
            parsed = identity(row['smiles'])
            if not parsed or parsed[0] != key:
                raise ValueError(f'Normalization differs from NIHNP census for {key}')
            vector = spectrum(row['precursor'], row['mz'], row['intensity'])
            if vector is not None:
                smiles[key] = parsed[1]
                scans[adduct][key].append(vector)
    keys = sorted(smiles)
    descriptors = {key: properties(smiles[key]) for key in keys}
    split = dict(zip(keys, folds_for([descriptors[k][1] for k in keys])))
    modes = {}
    for adduct, items in scans.items():
        ordered = sorted(items)
        modes[adduct] = {'matrix': vstack([centroid(items[k]) for k in ordered]),
                         'mass': np.array([descriptors[k][0] for k in ordered]),
                         'morgan': np.array([descriptors[k][2] for k in ordered], dtype=np.float32),
                         'fold': np.array([split[k] for k in ordered]), 'keys': ordered,
                         'scans': sum(len(rows) for rows in items.values()),
                         'scaffolds': len({descriptors[k][1] for k in ordered})}
    return modes


def grouped_validation(mode):
    gram = (mode['matrix'] @ mode['matrix'].T).toarray()
    out_kernel = tanimoto_squared(mode['morgan'], mode['morgan'])
    mass = mode['mass']
    validation = defaultdict(list)
    diagnostics = []
    for fold in range(4):
        train = np.flatnonzero(mode['fold'] != fold)
        held = np.flatnonzero(mode['fold'] == fold)
        train_gram = gram[np.ix_(train, train)]
        cross = gram[np.ix_(train, held)]
        cutoffs = np.abs(mass[held, None] - mass[None, held])
        np.fill_diagonal(cutoffs, np.inf)
        decoys = held[np.argsort(cutoffs, axis=1, kind='stable')[:, :min(24, len(held) - 1)]]
        windows = np.column_stack((held, decoys))
        fp = out_kernel[windows[:, :, None], train[None, None, :]]
        permuted = permute_labels(mass[train])
        nearest = cross.argmax(axis=0)
        neighbors = fp[np.arange(len(held)), :, nearest]
        validation['nearest'].extend(mean_rank(row, 0) for row in neighbors)
        for regularization in LAMBDAS:
            coef = coefficients(train_gram, cross, regularization).T
            validation[f'real_{regularization}'].extend(mean_rank(row, 0) for row in np.einsum('qkt,qt->qk', fp, coef))
            validation[f'permuted_{regularization}'].extend(mean_rank(row, 0) for row in np.einsum('qkt,qt->qk', fp[:, :, permuted], coef))
        diagnostics.append({'fold': fold, 'train': len(train), 'held_out': len(held),
                            'median_max_spectral_similarity': float(np.median(cross.max(axis=0))),
                            'median_max_decoy_mass_offset_Da': float(np.median(np.max(np.abs(mass[decoys] - mass[held, None]), axis=1)))})
    return gram, validation, diagnostics


def rank_stats(ranks):
    ranks = np.asarray(ranks)
    return {'entries': len(ranks), 'top1': int(np.count_nonzero(ranks == 1)),
            'mrr_at25': float(np.divide(1, ranks, where=(ranks > 0) & (ranks <= 25), out=np.zeros(len(ranks))).mean()) if len(ranks) else None}
