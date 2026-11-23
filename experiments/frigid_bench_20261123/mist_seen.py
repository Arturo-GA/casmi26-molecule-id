"""FRIGID-BENCH / MIST: is the accuracy of the public MIST checkpoint on our held-out molecules memory or transfer?
Stratifies the Tanimoto of the MIST fingerprint (bits with p >= 0.187) by whether the molecule has REAL spectra in the
public training data of the checkpoint (MassSpecGym train) and, for the rest, by the similarity to the nearest
MassSpecGym training structure.   .venv\Scripts\python.exe -X utf8 experiments\frigid_bench_20261123\mist_seen.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent


def tani(a, b):
    return (a & b).sum(-1) / np.maximum((a | b).sum(-1), 1)


def main():
    truth = pd.read_parquet(HERE / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    keys = pd.read_parquet(HERE / 'results' / 'mist' / 'mist_ref_keys.parquet')
    msg_tr = keys[(keys.source == 'msg') & (keys.split == 'train')]
    msg_other = set(keys[(keys.source == 'msg') & (keys.split != 'train')].inchikey)
    can_tr = set(keys[(keys.source == 'canopus') & (keys.split.isin(['train', 'unused']))].inchikey)
    tr_keys = set(msg_tr.inchikey)
    tr_fps = []
    for s in msg_tr.smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            tr_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096))
    out = {}
    for ck, rd in (('msg', 'p_spec'), ('canopus', 'p_spec')):
        z = np.load(HERE / 'results' / 'mist' / f'mist_{ck}_aug_ppm20.npz')
        sel = (z['tag'] == 'true') & z['ok']
        ids = z['molecule_id'][sel]
        P = z[rd][sel].astype(np.float32)
        rows = []
        for i, mid in enumerate(ids):
            t = truth.loc[mid]
            tb = np.zeros(4096, bool)
            tb[list(t.true_bits)] = True
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(t.smiles), 2, nBits=4096)
            nn = max(DataStructs.BulkTanimotoSimilarity(fp, tr_fps))
            rows.append(dict(molecule_id=mid, group=t.group, in_msg_train=t.ik14 in tr_keys, in_msg_valtest=t.ik14 in msg_other, in_canopus=t.ik14 in can_tr,
                             nn_msg_train=nn, tanimoto=float(tani(P[i] >= 0.187, tb)), hr=float(t.pred_true_tanimoto)))
        d = pd.DataFrame(rows)
        d['stratum'] = np.where(d.in_msg_train, 'A in MassSpecGym train', np.where(d.nn_msg_train >= 0.7, 'B not in train, neighbour >= 0.7',
                                np.where(d.nn_msg_train >= 0.5, 'C not in train, neighbour 0.5-0.7', 'D not in train, neighbour < 0.5')))
        print(f'\n== checkpoint {ck}: Tanimoto of the MIST fingerprint with the truth, by exposure of the molecule')
        for g, dg in d.groupby('group'):
            print(f'  group {g}: n {len(dg)} | all {dg.tanimoto.mean():.3f} | in MassSpecGym train {dg.in_msg_train.mean():.0%} | in its val/test {dg.in_msg_valtest.mean():.0%} | in NPLIB1 {dg.in_canopus.mean():.0%}')
            for s, ds in dg.groupby('stratum'):
                out[f'{ck}|{g}|{s}'] = dict(n=int(len(ds)), tanimoto=float(ds.tanimoto.mean()), share_ge_0_7=float((ds.tanimoto >= 0.7).mean()), hr=float(ds.hr.mean()),
                                            nn=float(ds.nn_msg_train.mean()))
                print(f'     {s:36s} n {len(ds):3d} | MIST {ds.tanimoto.mean():.3f} (>=0.7: {(ds.tanimoto >= 0.7).mean():.0%}) | our HR encoder {ds.hr.mean():.3f} | nearest training structure {ds.nn_msg_train.mean():.2f}')
        if ck == 'msg':
            d.to_parquet(HERE / 'private' / 'mist_seen.parquet', index=False)
    (HERE / 'results' / 'mist_seen.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
