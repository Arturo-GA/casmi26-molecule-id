"""P14 contracts for the broad fingerprint (run before trusting any P14 number).

1. Inference fingerprint == training table: HM.fingerprint(smiles, bits, selected) on the official normal form
   reproduces the rows of union_fpmulti_packed.npy for train structures (normalised or already normal) and for the
   pool candidates of the panel gate.
2. The Morgan block of the broad table is the table the adopted model was trained on (first 4096 columns).
3. A narrow (Morgan-4096) model scores the same candidates identically when it is given the broad table
   (ensemble_layout + column slice), so mixed ensembles are consistent.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p14_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
import hr_model as HM  # noqa: E402
from p0b_hybrid_fp import gate_candidates  # noqa: E402


def main():
    lay = json.loads((OUT / 'union_fpmulti_layout.json').read_text(encoding='utf-8'))
    bits, sel = lay['bits'], lay['selected']
    U = np.load(OUT / 'union_fpmulti_packed.npy', mmap_mode='r')
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'smiles'])
    nT = len(sm)
    smiles = np.concatenate([sm.normalized_smiles.values, pm.smiles.values])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    info = pd.read_parquet(OUT / 'union_norm_info.parquet')
    rng = np.random.default_rng(0)
    gate = gate_candidates(sm, ukey)
    gate = gate[gate >= nT]
    ch = np.where(info.changed.values[:nT])[0]
    pick = np.concatenate([rng.choice(nT, 300, replace=False), rng.choice(ch, 150, replace=False), rng.choice(gate, 200, replace=False)])
    bad = 0
    for i in pick:
        f = HM.fingerprint(smiles[i], bits, sel)
        row = np.unpackbits(np.asarray(U[i]))[:bits]
        bad += int(f is None or not (f == row).all())
    assert bad == 0, f'{bad} of {len(pick)} structures differ between inference and the training table'
    print(f'1. PASS inference fingerprint == training table on {len(pick)} structures (300 train, 150 train changed by the normal form, 200 gate pool candidates)')
    old = np.load(OUT / 'union_fp4096h_packed.npy', mmap_mode='r')
    idx = np.sort(rng.choice(len(old), 20000, replace=False))
    assert (np.asarray(old[idx]) == np.asarray(U[idx])[:, :512]).all()
    assert list(sel[:4096]) == list(range(4096))
    print('2. PASS Morgan block == table of the adopted model on 20 000 random union rows; selection starts with the Morgan block')
    name = 'P2h_list_k127_aug_e4'
    if (OUT / f'{name}.pt').is_file():
        net, cfg = HM.load_model(OUT / f'{name}.pt', 'cpu')
        wide_cfg = dict(cfg, bits=bits, selected=sel)
        b, s = HM.ensemble_layout([cfg, wide_cfg])
        assert b == bits and s == sel
        peaks = np.sort(rng.uniform(60, 400, 40))
        rows = [dict(ms2_mzs=peaks, ms2_normalized_intensities=rng.uniform(0.01, 1, 40), precursor_mz=401.12, adduct='[M+H]+',
                     ionization_mode='positive', instrument_type='timsTOF', collision_energy_ev=[40.0])]
        cand = rng.choice(nT, 25, replace=False)
        wide = np.unpackbits(np.asarray(U[cand]), axis=1)[:, :bits]
        a = HM.molecule_scores([(net, cfg)], rows, wide[:, :4096], None, 'cpu')
        c = HM.molecule_scores([(net, cfg)], rows, wide, None, 'cpu')
        assert np.allclose(a, c, atol=1e-9), float(np.abs(a - c).max())
        print('3. PASS a Morgan-4096 model gives identical scores from the broad table (max abs diff', float(np.abs(a - c).max()), ')')
    else:
        print('3. SKIPPED (validation model not on disk)')


if __name__ == '__main__':
    main()
