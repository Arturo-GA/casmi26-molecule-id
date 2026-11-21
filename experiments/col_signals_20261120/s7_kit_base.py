"""S7: the PUBLIC scorer recipe (kit sanpier/casmi-spectrum-model-v1, arm C0 of K1) as the honest spectral base.

Trained locally on every library with MY scaffold-disjoint holdout (scaffold hash < 0.15 and all np-examples are
never trained on), then used to score the realistic candidate pairs of s3 (tag v2). Output:
results/s3_pairs_s7.parquet (= v2 pairs + SPEC_KIT) and results/s3_queries_s7.parquet, to be read by s3_fuse.py.

    .cache\\casmi-gpu\\Scripts\\python.exe -I -B experiments\\col_signals_20261120\\s7_kit_base.py
"""
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
ROOT = HERE.parents[1]
WORK = R / 'k_local'
EPOCHS = int(os.environ.get('S7_EPOCHS', '30'))
STEPS = 500


def fp2048(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(256, np.uint8)
    return np.packbits(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(m).astype(np.uint8))


def main():
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731
    sys.path.insert(0, str(HERE))
    from s3_increment import hsplit, keep_flag

    # ---------------- candidate fingerprints (2048 bits, as the kit) for every union structure
    sm = pd.read_parquet(R / 'struct_meta.parquet')
    pm = pd.read_parquet(R / 'pool_meta.parquet')
    nT = len(sm)
    fpfile = R / 'union_fp2048_packed.npy'
    if not fpfile.exists():
        smiles = np.concatenate([sm.normalized_smiles.values, pm.smiles.values]).tolist()
        with Pool(10) as p:
            packed = np.stack(p.map(fp2048, smiles, chunksize=4000))
        np.save(fpfile, packed)
    packed = np.load(fpfile)
    log('union fp2048', packed.shape)

    # ---------------- kit code (identical to the Kaggle kernel body, arm C0)
    os.environ['CASMI_TRAIN'] = str(ROOT / 'data' / 'train.parquet')
    os.environ['CASMI_WORK'] = str(WORK)
    ns = {'SEED': 1, 'ARMS': 'C0', 'EPOCHS': EPOCHS, 'STEPS': STEPS, 'N_VAL': 2000, 'EVAL_EVERY': 10, 'DEADLINE_H': 99,
          'EXTRA_COLS': True, '__name__': 'k1body'}
    body = (HERE / 'kaggle_k1' / 'kernel_body.py').read_text(encoding='utf-8').rsplit('\nmain()', 1)[0]
    exec(compile(body, 'kernel_body', 'exec'), ns)
    import torch
    from torch.nn import functional as F
    cfg, K = ns['CFG'], ns['K']
    spec, mol, fps, meta, ctx, keepv = ns['prepare']()
    n = len(spec)
    xmm = np.memmap(WORK / 'peaks.bin', mode='r', dtype='<f2', shape=(n, K, 5))
    # ---------------- my split: scaffold-disjoint holdout + np-examples
    scaf = pd.Series(np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values), index=sm.inchikey14.values)
    hh = np.array([hsplit(s) for s in scaf.reindex(mol.key.values).values])
    hold = (hh < 0.15) | mol.is_np.values
    train_ids = np.where(~hold)[0]
    log('split train', len(train_ids), 'holdout', int(hold.sum()))
    device = torch.device('cuda')
    lengths, adduct_id, grp, mol_idx = spec.length.values, spec.adduct_id.values, spec.grp.values, spec.mol_idx.values
    by_mol = {int(i): g for i, g in pd.Series(np.arange(n)).groupby(mol_idx).indices.items()}
    pools = ns['hard_pools'](mol.mass.values, mol.formula.values, train_ids, cfg['negative_pool'])
    log('pools done')

    def batch(rows, augment=False):
        x = torch.tensor(np.asarray(xmm[rows]), device=device, dtype=torch.float32)
        if augment:
            it = (x[:, :, 1].square() * torch.exp(.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            x[:, :, 1] = it.sqrt()
            x[:, :, 2] = torch.log1p(100 * it) / np.log(101)
        return (x, torch.tensor(lengths[rows], device=device, dtype=torch.long), torch.tensor(meta[rows], device=device),
                torch.tensor(adduct_id[rows], device=device, dtype=torch.long), None)

    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    model = ns['SpectrumCandidateModel'](cfg, False, False, False, ctx.shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda')
    counts = fps[train_ids].sum(0).astype(np.float64)
    pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1), 1, 20), device=device, dtype=torch.float32)
    for ep in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for _ in range(STEPS):
            bid = rng.choice(train_ids, cfg['batch_size'], replace=False)
            sr = np.array([rng.choice(by_mol[int(i)]) for i in bid])
            neg = np.stack([rng.choice(pools[int(i)], cfg['hard_negatives'], replace=len(pools[int(i)]) < cfg['hard_negatives']) for i in bid])
            fp = torch.tensor(fps[bid], device=device, dtype=torch.float32)
            negfp = torch.tensor(fps[neg.reshape(-1)], device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                z, pred = model.encode_spectra(*batch(sr, augment=True))
                m = model.encode_molecules(fp)
                nm = model.encode_molecules(negfp).reshape(len(bid), cfg['hard_negatives'], -1)
                positive = z @ m.T / cfg['temperature']
                negative = torch.einsum('bd,bkd->bk', z, nm) / cfg['temperature']
                dup = np.isin(neg, bid)
                for r in range(len(neg)):
                    seen = set()
                    for j, k in enumerate(neg[r]):
                        if int(k) in seen:
                            dup[r, j] = True
                        seen.add(int(k))
                negative = negative.masked_fill(torch.tensor(dup, device=device), float('-inf'))
                loss = F.cross_entropy(torch.cat([positive, negative], 1), torch.arange(len(bid), device=device)) \
                    + cfg['aux_weight'] * F.binary_cross_entropy_with_logits(pred, fp, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        log('KIT ep', ep, 'loss', round(float(np.mean(losses)), 4))
    torch.save(model.state_dict(), WORK / 'kit_c0_scaffold_holdout.pt')

    # ---------------- score the s3 candidate pairs with the kit model
    pairs = pd.read_parquet(R / 's3_pairs_v2.parquet')
    qi = pd.read_parquet(R / 's3_queries_v2.parquet')
    kit_idx = pd.Series(np.arange(len(mol)), index=mol.key.values)
    is_e180 = spec.lib.values == 'enveda-180'
    is_npx = spec.lib.values == 'enveda-np-examples'
    a7 = np.isin(spec.adduct.values, ns['A7'])
    kf = np.zeros(n, bool)
    sub = spec[is_e180 & a7].rename(columns={'key': 'inchikey14'}).copy()
    sub['collision_energy_orig'] = sub.collision_energy_orig.astype(str).str.replace(';', ',', regex=False)
    kf[np.where(is_e180 & a7)[0]] = keep_flag(sub)          # the same thinning as s3
    model.eval()
    score = np.zeros(len(pairs), np.float32)
    qv = pairs.q.values
    cv = pairs.c.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    n_used = []
    with torch.inference_mode():
        for a, b in zip(bounds[:-1], bounds[1:]):
            q = qv[a]
            key = sm.inchikey14.values[q]
            rows = by_mol[int(kit_idx[key])]
            rows = rows[is_npx[rows]] if sm.in_np_examples.values[q] else rows[kf[rows]]
            if not len(rows):
                rows = by_mol[int(kit_idx[key])][:1]
            zs, ps = 0, 0
            for st in range(0, len(rows), 256):
                z, p = model.encode_spectra(*batch(rows[st:st + 256]))
                zs, ps = zs + z.sum(0), ps + p.sum(0)
            fp = torch.tensor(np.unpackbits(packed[cv[a:b]], axis=1), device=device, dtype=torch.float32)
            s = (model.encode_molecules(fp) @ (zs / len(rows))) / cfg['temperature'] + cfg['fp_score_weight'] * (fp @ (ps / len(rows))) / cfg['fp_bits']
            score[a:b] = s.float().cpu().numpy()
            n_used.append(len(rows))
    pairs['SPEC_KIT'] = score
    pairs.to_parquet(R / 's3_pairs_s7.parquet')
    qi.to_parquet(R / 's3_queries_s7.parquet')
    json.dump({'epochs': EPOCHS, 'steps': STEPS, 'train_molecules': int(len(train_ids)), 'holdout_molecules': int(hold.sum()),
               'mean_spectra_per_query': float(np.mean(n_used))}, open(R / 's7_build.json', 'w'), indent=1)
    del xmm
    log('S7 done; pairs', len(pairs))


if __name__ == '__main__':
    main()
