"""Cache only candidate fingerprints absent from the catalogue before inference."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from rdkit import RDLogger, rdBase

from download import ASSETS
from model import digest
from run import Banks, CACHE, PANELS, baseline, native_external


def prepare(key):
    bank = Banks()
    print('64 published MARINA rows match recomputed fingerprint columns and molecular masses', flush=True)
    selected = set()
    for panel in PANELS:
        native, *_ = baseline(panel, key)
        extras, _ = native_external(panel)
        selected.update(s for values in native.values() for s in values)
        selected.update(s for values in extras.values() for s in values.values())
    outside = [smiles for smiles in sorted(selected) if smiles not in bank.exact and bank.canonical(smiles) not in bank.exact]
    columns, pointers = [], [0]
    for i, smiles in enumerate(outside, 1):
        cols = bank.features(smiles).astype(np.int32)
        columns.append(cols)
        pointers.append(pointers[-1] + len(cols))
        if i % 2000 == 0:
            print('External fingerprints prepared', i, '/', len(outside), flush=True)
    np.savez(CACHE, smiles=np.array(outside), ptr=np.array(pointers),
             columns=np.concatenate(columns) if columns else np.empty(0, dtype=np.int32),
             vocab_sha=digest(ASSETS / 'bitinfo_to_idx.pkl'), rdkit=rdBase.rdkitVersion)
    print('External fingerprints prepared', len(outside), 'from', len(selected), 'distinct SMILES', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    RDLogger.DisableLog('rdApp.*')
    assert rdBase.rdkitVersion == '2026.03.3'
    prepare(lru_cache(None)(metric_key))
