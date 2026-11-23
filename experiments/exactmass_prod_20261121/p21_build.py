"""P21 (build): a large bench of molecules the validation HR model never saw, to tune the documentation rule.

Queries: training structures outside enveda-180 and outside the panel whose scaffold hash is below 0.22 (the validation
model P2h was fitted on hash >= 0.22 only). Up to 3 spectra per molecule (seeded), as many as a test molecule has.
Candidates: union structures (train + pool) within +-10 ppm of the true mass, one per 14-character key.
Score: fingerprint . mean bit logits of P2h. Documentation from the public pool table.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p21_build.py [MODEL]
Output: results/p21_pairs.parquet (q, key, is_true, hr), results/p21_queries.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import hr_model as HM  # noqa: E402
from s3_increment import MONO, hsplit, parse_formula  # noqa: E402

DEV = 'cuda'
MAX_SPEC = 3


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'P2h_list_k127_aug_e4'
    t0 = time.time()
    rng = np.random.default_rng(0)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet')
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'formula'])
    nT = len(sm)
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    fcache, mass = {}, np.zeros(len(ukey))
    for i, f in enumerate(np.concatenate([sm.molecular_formula.values, pm.formula.values])):
        if f not in fcache:
            fcache[f] = sum(MONO.get(e, np.nan) * n for e, n in parse_formula(f).items())
        mass[i] = fcache[f]
    U = np.load(OUT / 'union_fp4096h_packed.npy')
    usable = ~np.isnan(mass) & U.any(1)
    order = np.where(usable)[0][np.argsort(mass[usable], kind='stable')]
    ms = mass[order]
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    q_idx = np.where(~sm.in_enveda180.values & ~sm.in_np_examples.values & (h < 0.22) & usable[:nT])[0]
    net, cfg = HM.load_model(OUT / f'{name}.pt', DEV)
    assert cfg['scope'] == 'bench' and cfg['bits'] == 4096, cfg
    pk = pd.read_parquet(SRC / 'packall_meta.parquet')
    idx = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    mol = idx.reindex(pk.inchikey14.values).values.astype(np.int64)
    isq = np.zeros(nT, bool)
    isq[q_idx] = True
    rows = np.where(isq[mol] & (pk.ingest_lib.values != 'enveda-180') & (pk.ingest_lib.values != 'enveda-np-examples'))[0]
    rows = rows[rng.permutation(len(rows))]
    keep = pd.Series(mol[rows]).groupby(mol[rows]).cumcount().values < MAX_SPEC
    rows = np.sort(rows[keep])
    print(f'query molecules {len(q_idx)} | spectra used {len(rows)} (at most {MAX_SPEC} each) [{time.time() - t0:.0f}s]', flush=True)
    # meta features exactly as p1_train.py builds them, with the adduct vocabulary of the model
    amap = {a: i for i, a in enumerate(cfg['adducts'])}
    sub = pk.iloc[rows]
    ad = sub.adduct.map(amap).fillna(HM.N_ADDUCT).astype(int).values
    ins = sub.instrument_type.fillna('').str.lower()
    fam = np.where(ins.str.contains('tims'), 0, np.where(ins.str.contains('orbitrap|qft|itft|ft|exactive'), 1, np.where(ins.str.contains('tof'), 2, 3)))
    meta = np.zeros((len(sub), HM.N_META), np.float32)
    o = HM.N_ADDUCT + 5
    meta[np.arange(len(sub)), ad] = 1
    meta[np.arange(len(sub)), HM.N_ADDUCT + 1 + fam] = 1
    meta[:, o] = np.clip(np.nan_to_num(sub.ce_mean.values, nan=0.0), 0, 500) / 100
    meta[:, o + 1] = np.isfinite(sub.ce_mean.values)
    meta[:, o + 2] = np.clip(sub.ce_n.values, 0, 6) / 3.0
    meta[:, o + 3] = np.where(sub.ionization_mode.values == 'positive', 1.0, -1.0)
    meta[:, o + 4] = sub.precursor_mz.values / 1000.0
    mz_all = np.load(SRC / 'packall_mz.npy', mmap_mode='r')
    it_all = np.load(SRC / 'packall_it.npy', mmap_mode='r')
    um, inv = np.unique(mol[rows], return_inverse=True)
    agg = torch.zeros(len(um), 4096, device=DEV)
    cnt = torch.tensor(np.bincount(inv, minlength=len(um)), device=DEV, dtype=torch.float32)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(rows), 2048):
            r = rows[s:s + 2048]
            mz = torch.tensor(np.asarray(mz_all[r]), device=DEV)
            it = torch.tensor(np.asarray(it_all[r]), device=DEV)
            pmz = torch.tensor(sub.precursor_mz.values[s:s + 2048].astype(np.float32), device=DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                zz = net(mz, it, pmz, torch.tensor(meta[s:s + 2048], device=DEV)).float()
            agg.index_add_(0, torch.tensor(inv[s:s + 2048], device=DEV), zz)
    logit = (agg / cnt[:, None]).cpu().numpy()
    print(f'logits for {len(um)} molecules [{time.time() - t0:.0f}s]', flush=True)
    kid = pd.factorize(ukey)[0]
    out_q, out_k, out_t, out_s = [], [], [], []
    lo = np.searchsorted(ms, mass[um] * (1 - 10e-6))
    hi = np.searchsorted(ms, mass[um] * (1 + 10e-6))
    for j, m in enumerate(um):
        cand = order[lo[j]:hi[j]]
        sc = np.unpackbits(U[cand], axis=1).astype(np.float32) @ logit[j]
        d = pd.DataFrame({'k': kid[cand], 's': sc}).groupby('k', sort=False).s.max()      # one candidate per key
        keys = d.index.values
        out_q.append(np.full(len(keys), m, np.int32))
        out_k.append(keys.astype(np.int32))
        out_t.append(keys == kid[m])
        out_s.append(d.values.astype(np.float32))
    pairs = pd.DataFrame({'q': np.concatenate(out_q), 'kid': np.concatenate(out_k), 'is_true': np.concatenate(out_t), 'hr': np.concatenate(out_s)})
    key_of = pd.Series(ukey).groupby(kid).first()
    pairs['key'] = key_of.reindex(pairs.kid.values).values
    pairs.drop(columns='kid').to_parquet(OUT / 'p21_pairs.parquet', index=False)
    libs = pk.iloc[rows].assign(m=mol[rows]).groupby('m').ingest_lib.agg(lambda x: ';'.join(sorted(set(x))))
    nlib = pk.assign(m=mol)[isq[mol]].groupby('m').ingest_lib.nunique()
    q = pd.DataFrame({'q': um, 'key': sm.inchikey14.values[um], 'mass': mass[um], 'n_spec_used': np.bincount(inv, minlength=len(um)),
                      'libs_used': libs.reindex(um).values, 'n_libs_total': nlib.reindex(um).values})
    q.to_parquet(OUT / 'p21_queries.parquet', index=False)
    n_c = pairs.groupby('q').size()
    print(f'pairs {len(pairs)} | queries {len(q)} | median candidates {n_c.median():.0f} | truth present {pairs.groupby("q").is_true.sum().eq(1).mean():.4f} [{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()
