"""Rerank the final CASMI list and virtual candidates using measured MS/MS."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
import torch

from metric_key import metric_key
from mist.data.data import Spectra
from mist.data.featurizers import PeakFormula
from mist.data.input_signal import collate_spectrum_only
from mist.models.scaled_mist import ScaledMIST


MODEL_HASH = '9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177'
PROTON = 1.007276466621
QUERY_COLUMNS = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz',
                 'instrument_type', 'ms2_mzs', 'ms2_normalized_intensities']
BASE_COLUMNS = ['molecule_id', 'smiles']
PROPOSAL_COLUMNS = ['molecule_id', 'arm', 'rank', 'smiles']
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
key = lru_cache(maxsize=25000)(metric_key)


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


@lru_cache(maxsize=25000)
def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return '', 0.
    return rdMolDescriptors.CalcMolFormula(mol), Descriptors.ExactMolWt(mol)


@lru_cache(maxsize=25000)
def active_bits(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.asarray(GENERATOR.GetFingerprint(mol).GetOnBits(), dtype=np.int32)


def eligible_scans(base, queries):
    protonated = queries[queries.adduct.eq('[M+H]+')].copy()
    protonated['neutral'] = protonated.precursor_mz - PROTON
    in_range = protonated[protonated.neutral.between(157, 500)]
    measured = protonated.groupby('molecule_id').neutral.agg(list).to_dict()
    eligible_ids = set(in_range.molecule_id)
    forms = {}
    for mid, structure_list in base.itertuples(index=False):
        if mid not in eligible_ids:
            continue
        unique = {}
        for raw in structure_list.split(';'):
            smiles = raw.strip()
            identity = key(smiles)
            if identity:
                unique.setdefault(identity, smiles)
            if len(unique) == 5:
                break
        front = [formula(smiles) for smiles in unique.values()]
        votes = Counter(f for f, _ in front if f)
        majority = next((f for f, count in votes.items() if count > len(front) / 2), '')
        if majority:
            mass = next(mass for f, mass in front if f == majority)
            if any(abs(mass - observed) <= observed * 1.e-5 for observed in measured[mid]):
                forms[mid] = majority
    return in_range.assign(formula=in_range.molecule_id.map(forms)).dropna(subset=['formula'])


def featurize(scans, work):
    with h5py.File(work / 'spec_files.hdf5', 'w') as handle:
        for row in scans.itertuples():
            peaks = [f'{m} {i}' for m, i in zip(row.ms2_mzs, row.ms2_normalized_intensities, strict=True)]
            handle.create_dataset(row.spectrum_id + '.ms', data='\n'.join([f'>parentmass {row.precursor_mz}', *peaks]))
    reader = PeakFormula(dataset_root=work, max_peaks=10, subformula_ppm=20., merge_collision_energies=True)
    rows, mids = [], []
    try:
        for row in scans.itertuples():
            name = str(row.instrument_type).lower()
            instrument = 'Orbitrap' if 'orbitrap' in name else 'QTOF' if 'tof' in name else 'Unknown'
            spectrum = Spectra(spectra_name=row.spectrum_id, spectra_formula=row.formula,
                               instrument=instrument, ionization=row.adduct)
            features = reader.featurize(spectrum)
            length = len(features['form_vec'])
            if length <= 1:
                continue
            pad = 11 - length
            rows.append(dict(form_vec=np.pad(features['form_vec'], ((0, pad), (0, 0))),
                             ion_vec=np.pad(features['ion_vec'], (0, pad)),
                             intens=np.pad(features['frag_intens'], (0, pad)),
                             peak_type=np.pad(features['peak_type'], (0, pad)),
                             lengths=length, instruments=features['instrument'], row_index=len(rows)))
            mids.append(row.molecule_id)
    finally:
        if reader.spectrum_store._handle is not None:
            reader.spectrum_store._handle.close()
    return rows, mids


def encode(scans, checkpoint_path, device, work):
    with TemporaryDirectory(dir=work) as tmp:
        rows, mids = featurize(scans, Path(tmp))
    if not rows:
        return pd.DataFrame(columns=range(4096)), 0
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = ScaledMIST(**checkpoint['config']['model'])
    model.load_state_dict(checkpoint['ema_model'], strict=True)
    del checkpoint
    torch.set_num_threads(4)
    model.to(device).eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = collate_spectrum_only(rows[start:start + 32])
            batch.pop('row_indices')
            values, _ = model({name: tensor.to(device) for name, tensor in batch.items()})
            probabilities.extend(values.float().cpu().numpy())
    encoded = pd.DataFrame(probabilities, index=mids, columns=range(4096)).groupby(level=0, sort=True).mean()
    values = encoded.to_numpy()
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Invalid MIST probabilities')
    return encoded, len(rows)


def propose(base, virtual, forms, encoded):
    if len(encoded) < 2:
        # Preserve the frozen protocol's minimum cohort for its paired control.
        return {}
    scores = {}
    for mid, structures in base.itertuples(index=False):
        source = virtual.get(mid, {}).get('smiles', [])
        if mid not in encoded.index or not source:
            continue
        probabilities = encoded.loc[mid].to_numpy(dtype=np.float32)
        norm = np.linalg.norm(probabilities)
        if norm == 0:
            continue
        probabilities = probabilities / norm
        incumbent = [s.strip() for s in structures.split(';') if s.strip()]
        candidates = [*incumbent, *source]
        ranked = []
        for raw in candidates:
            smiles = raw.strip()
            if not smiles or formula(smiles)[0] != forms[mid]:
                continue
            bits = active_bits(smiles)
            if not len(bits):
                continue
            score = float(probabilities[bits].sum() / np.sqrt(len(bits)))
            ranked.append((score, smiles))
        # Per-connectivity maxima follow the same ordering as the raw scores.
        # Canonicalize until the first two distinct valid structures are known.
        leaders = {}
        for score, smiles in sorted(ranked, reverse=True):
            identity = key(smiles)
            if identity:
                leaders.setdefault(identity, (score, smiles))
            if len(leaders) == 2:
                break
        if len(leaders) < 2:
            continue
        (first, (score, winner)), (_, (second_score, _)) = leaders.items()
        if score <= second_score or winner in incumbent:
            continue
        originals = {key(s) for s in incumbent}
        if first not in originals and any(
                formula(s)[0] == forms[mid] and len(active_bits(s)) and key(s) for s in incumbent):
            scores[mid] = winner
    return scores


def apply(base, proposals):
    result = base.copy()
    for idx, (mid, structures) in enumerate(base.itertuples(index=False)):
        if mid not in proposals:
            continue
        retained = [s for s in structures.split(';') if s.strip()][:24]
        candidate = proposals[mid]
        identity = key(candidate)
        if not identity or identity in {key(s.strip()) for s in retained}:
            raise ValueError('Insertion violates candidate integrity')
        result.at[idx, 'smiles'] = ';'.join(retained[:4] + [candidate] + retained[4:])
    return result


def run(query_path, base_path, vt_path, checkpoint, output, receipt_path, proposals_path, device):
    start = perf_counter()
    paths = dict(query=query_path, base=base_path, virtual=vt_path, checkpoint=checkpoint)
    hashes = {name: digest(path) for name, path in paths.items()}
    if hashes['checkpoint'] != MODEL_HASH or rdkit.__version__ != '2026.03.3':
        raise ValueError('Expected pinned public checkpoint and CASMI RDKit 2026.03.3')
    base = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    queries = pd.read_parquet(query_path, columns=QUERY_COLUMNS)
    virtual = json.loads(vt_path.read_bytes())
    if (list(base.columns) != BASE_COLUMNS or not base.molecule_id.is_unique
            or not queries.spectrum_id.is_unique or set(queries.molecule_id) != set(base.molecule_id)
            or not isinstance(virtual, dict) or not set(virtual) <= set(base.molecule_id)
            or base.smiles.str.split(';').str.len().gt(25).any()):
        raise ValueError('Invalid rerun query IDs or baseline CSV')
    for entry in virtual.values():
        if not isinstance(entry, dict):
            raise ValueError('Invalid VT entry')
        structures = entry.get('smiles', [])
        if not isinstance(structures, list) or len(structures) > 50 or not all(isinstance(s, str) for s in structures):
            raise ValueError('Invalid VT50 window')
    scans = eligible_scans(base, queries)
    print(f'[exp14] eligible {scans.molecule_id.nunique()}/{len(base)} queries after {perf_counter()-start:.1f}s', flush=True)
    features, encoded_scans = encode(scans, checkpoint, device, output.parent)
    print(f'[exp14] encoded {len(features)} queries after {perf_counter()-start:.1f}s', flush=True)
    formulas = scans.drop_duplicates('molecule_id').set_index('molecule_id').formula
    proposals = propose(base, virtual, formulas, features)
    after = apply(base, proposals)
    if after.smiles.str.split(';').str.len().max() > 25:
        raise ValueError('Exceeded 25 candidates')
    contents = after.to_csv(index=False, lineterminator='\n').encode('utf-8') if proposals else base_path.read_bytes()
    output.write_bytes(contents)
    if proposals_path is not None:
        pd.DataFrame([(mid, 'real', 1, s) for mid, s in proposals.items()], columns=PROPOSAL_COLUMNS).to_csv(
            proposals_path, index=False, lineterminator='\n')
    receipt = dict(input_sha256=hashes, output_sha256=digest(output), queries=len(base),
                   spectra=len(queries), virtual_queries=len(virtual), eligible_queries=scans.molecule_id.nunique(),
                   eligible_scans=len(scans), encoded_queries=len(features), encoded_scans=encoded_scans,
                   changed_lists=len(proposals), max_candidates=int(after.smiles.str.split(';').str.len().max()),
                   device=device, torch=torch.__version__, rdkit=rdkit.__version__, h5py=h5py.__version__,
                   elapsed_seconds=round(perf_counter() - start, 3))
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('query', 'base', 'vt', 'checkpoint', 'output', 'receipt'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--proposals', type=Path)
    parser.add_argument('--device', default='cuda:0')
    arg = parser.parse_args()
    run(arg.query, arg.base, arg.vt, arg.checkpoint, arg.output, arg.receipt, arg.proposals, arg.device)
