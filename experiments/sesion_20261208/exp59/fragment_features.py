"""Fixed pairwise-isomer features from ICEBERG profiles and measured fragments."""

from functools import lru_cache
import os
import sys

import numpy as np
from rdkit import Chem

from cohort import HERE, ROOT


CACHE = HERE/'numba_cache'
CACHE.mkdir(exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = str(CACHE)
sys.path.insert(0,str(ROOT/'exp09/runtime'))
from sim_core import compare_rows, prepare_scan
from run import merge_profiles


NAMES = ['native_cosine','observed_intensity_supported','simulated_intensity_supported',
         'fraction_simulated_peaks_supported','unique_fragment_support','motif_loss_support']
MATCH = .02
LOSSES = np.array([18.010564684,27.994914620,43.989829239,17.026549101])
SMARTS = [Chem.MolFromSmarts(expr) for expr in (
    '[O;H1]-[#6]', '[C;X3]=[O;X1]', '[C;X3](=[O;X1])-[O;H1,-1]',
    '[N;X3;H1,H2;!$(N-C=O)]',
)]
if any(query is None for query in SMARTS):
    raise ValueError('One of the frozen motif patterns is invalid')


@lru_cache(maxsize=None)
def motifs(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Candidate has invalid molecular structure')
    return LOSSES[[mol.HasSubstructMatch(p) for p in SMARTS]]


def exclusive(profiles):
    labels = [np.asarray(w)>=.1*max(w) for _,w in profiles]
    masks = []
    for j,(mz,_) in enumerate(profiles):
        others = np.sort(np.concatenate([m[labels[i]] for i,(m,_) in enumerate(profiles) if i!=j]))
        low = np.searchsorted(others,mz-MATCH,side='left')
        high = np.searchsorted(others,mz+MATCH,side='right')
        masks.append(labels[j] & (low==high))
    return masks


def one_to_one(mz, obs, cutoff):
    chosen = []
    i = 0
    for j, m in enumerate(mz):
        if m>=cutoff:
            break
        while i<len(obs) and obs[i]<m-MATCH:
            i+=1
        if i<len(obs) and obs[i]<=m+MATCH:
            chosen.append((j,i))
            i+=1
    if not chosen:
        return np.empty(0,dtype=int),np.empty(0,dtype=int)
    return np.asarray(chosen,dtype=int).T


def scan_features(profiles, candidate_motifs, uniqueness, scan):
    precursor, obs, signal = scan
    cutoff = precursor-1.5
    offsets = np.r_[0,np.cumsum([len(v[0]) for v in profiles])].astype(np.int64)
    shapes = [v[0] for v in profiles]
    values = [v[1] for v in profiles]
    native = compare_rows(np.arange(len(profiles),dtype=np.int64),offsets,np.concatenate(shapes),
                          np.concatenate(values),obs,signal,cutoff)
    features = np.zeros((len(profiles),len(NAMES)))
    features[:,0] = native
    for j,(mz,w) in enumerate(profiles):
        supported, measured = one_to_one(mz,obs,cutoff)
        if not len(supported):
            continue
        active = mz<cutoff
        pair_weight = w[supported]*signal[measured]
        features[j,1] = np.square(signal[measured]).sum()
        features[j,2] = np.square(w[supported]).sum()/max(np.square(w[active]).sum(),1e-12)
        features[j,3] = len(supported)/int(active.sum())
        features[j,4] = pair_weight[uniqueness[j][supported]].sum()
        loss_distances = np.abs((precursor-mz[supported])[:,None]-candidate_motifs[j][None,:])
        features[j,5] = pair_weight[(loss_distances<=MATCH).any(axis=1)].sum()
    return features


def group_features(candidates, profiles, acquisitions):
    if len(candidates)<2 or len(candidates)!=len(profiles):
        raise ValueError('Expected a complete candidate group with at least one rival')
    if not acquisitions:
        raise ValueError('No valid spectra')
    structures = [motifs(item['smiles']) for item in candidates]
    uniqueness = exclusive(profiles)
    return np.mean([scan_features(profiles,structures,uniqueness,scan) for scan in acquisitions],axis=0)


def observation(row):
    obs, signal = prepare_scan(row.precursor_mz,row.ms2_mzs,row.ms2_normalized_intensities)
    return (row.precursor_mz,obs,signal) if len(obs) else None


def profile(triplet,mass):
    if triplet is None or len(triplet)!=3:
        return None
    coords, weights = merge_profiles(triplet,mass)
    if not len(coords) or not np.isfinite(coords).all() or not np.isfinite(weights).all():
        return None
    return coords,weights
