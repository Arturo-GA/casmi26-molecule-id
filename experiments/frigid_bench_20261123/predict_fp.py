"""FRIGID-BENCH: predicted Morgan-4096 fingerprints of the held-out molecules with our spectrum->fingerprint model.

    .cache\\casmi-gpu\\Scripts\\python.exe -X utf8 experiments\\frigid_bench_20261123\\predict_fp.py [MODEL_NAME ...]
Models: experiments/exactmass_prod_20261121/results/<NAME>.pt (default P2h_list_k127_aug_e4, the validation model that
never saw these molecules). Output:
  payload/frigid_in.parquet    molecule_id, formula, heavy_atoms, fp_bits (on bits of the PREDICTED fingerprint),
                               fp_top (the 256 most probable bits) and fp_prob (their probabilities); no identity
  private/frigid_truth.parquet molecule_id, group, ik14, smiles, true_bits
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments' / 'exactmass_prod_20261121'
FT = ROOT / 'experiments' / 'ice_ft_own_20261123'
SRC = ROOT / 'experiments' / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(EXP))
import hr_model as HM  # noqa: E402


def main():
    names = sys.argv[1:] or ['P2h_list_k127_aug_e4']
    (HERE / 'payload').mkdir(exist_ok=True)
    (HERE / 'private').mkdir(exist_ok=True)
    truth = pd.read_parquet(FT / 'private' / 'I_truth.parquet')                  # molecule_id, group, ik14
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'molecular_formula']).drop_duplicates('inchikey14')
    truth = truth.merge(sm, left_on='ik14', right_on='inchikey14', how='left')
    mid = dict(zip(truth.ik14, truth.molecule_id))
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    need = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = {}
    for g in range(pf.metadata.num_row_groups):
        head = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14']).to_pandas()
        m = head.inchikey14.isin(mid).values & head.ingest_lib.isin(['enveda-180', 'enveda-np-examples']).values
        if m.any():
            for r in pf.read_row_group(g, columns=need).to_pandas()[m].to_dict('records'):
                rows.setdefault(mid[r['inchikey14']], []).append(r)
    models = [HM.load_model(EXP / 'results' / f'{n}.pt') for n in names]
    nets, cfg = [m[0] for m in models], models[0][1]
    assert all(m[1]['bits'] == 4096 for m in models), 'Morgan-4096 models only'
    out, tr = [], []
    stats = dict(models=names, molecules=0, spectra=0)
    for r in truth.itertuples(index=False):
        sp = rows.get(r.molecule_id, [])
        if not sp or not isinstance(r.normalized_smiles, str):
            continue
        z = HM.spectrum_logits(nets, cfg, sp).mean(0)                           # mean bit logits over the molecule's spectra
        p = 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
        top = np.argsort(-p)[:256]
        tb = HM.fingerprint(r.normalized_smiles, 4096)
        if tb is None:
            continue
        true_bits = np.flatnonzero(tb)
        from rdkit import Chem
        ha = Chem.MolFromSmiles(r.normalized_smiles).GetNumHeavyAtoms()
        pred_bits = np.flatnonzero(p >= 0.5)
        inter = len(set(pred_bits) & set(true_bits))
        tani = inter / max(len(set(pred_bits) | set(true_bits)), 1)
        out.append(dict(molecule_id=r.molecule_id, formula=r.molecular_formula, heavy_atoms=int(ha), fp_bits=pred_bits.astype(np.int32).tolist(),
                        fp_top=top.astype(np.int32).tolist(), fp_prob=p[top].astype(np.float32).tolist(), n_spectra=len(sp)))
        tr.append(dict(molecule_id=r.molecule_id, group=r.group, ik14=r.ik14, smiles=r.normalized_smiles, true_bits=true_bits.astype(np.int32).tolist(),
                       pred_true_tanimoto=float(tani), n_pred=int(len(pred_bits)), n_true=int(len(true_bits))))
        stats['molecules'] += 1
        stats['spectra'] += len(sp)
    pd.DataFrame(out).to_parquet(HERE / 'payload' / 'frigid_in.parquet', index=False)
    t = pd.DataFrame(tr)
    t.to_parquet(HERE / 'private' / 'frigid_truth.parquet', index=False)
    # the same table with the TRUE fingerprint as input: ceiling of the decoder
    o = pd.DataFrame(out).merge(t[['molecule_id', 'true_bits']], on='molecule_id')
    o['fp_bits'] = o.true_bits
    o.drop(columns=['true_bits', 'fp_top', 'fp_prob']).to_parquet(HERE / 'payload' / 'frigid_in_oracle.parquet', index=False)
    for g, d in list(t.groupby('group')) + [('all', t)]:
        stats[f'{g}'] = dict(n=int(len(d)), tanimoto_pred_vs_true_mean=float(d.pred_true_tanimoto.mean()), tanimoto_median=float(d.pred_true_tanimoto.median()),
                             bits_pred_mean=float(d.n_pred.mean()), bits_true_mean=float(d.n_true.mean()), share_tanimoto_ge_0_7=float((d.pred_true_tanimoto >= 0.7).mean()))
    (HERE / 'payload' / 'predict_fp.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
