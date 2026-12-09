"""Score (query spectrum, candidate molecule) pairs with a trained FraGNNet checkpoint: the candidate's spectrum is predicted under the
query's metadata (adduct, instrument, CE, fragmentation mode) and compared with the measured query spectrum (FraGNNet's own
cos_sim metrics from inference_with_ground_truth_step). Run with the fgn env.
  make  <query_proc_dir> <pairs.csv: query_spec_id,cand_mol_id[,tag]> <cand_proc_dir> <out_dir>   -> out_dir/{spec_df.pkl, split/test_ids.csv, pairs_index.csv}
  score <cfg.yml> <ckpt> <out_dir> <cand_proc_dir> <cand_frag_dags_dir> <scores.csv>
"""
import os, sys
import numpy as np, pandas as pd


def make(qdir, pairs_csv, cdir, out):
    os.makedirs(os.path.join(out, 'split'), exist_ok=True)
    Q = pd.read_pickle(os.path.join(qdir, 'spec_df.pkl')).set_index('spec_id', drop=False)
    P = pd.read_csv(pairs_csv); C = pd.read_pickle(os.path.join(cdir, 'mol_df.pkl'))
    assert P.cand_mol_id.isin(C.mol_id).all(), 'candidate mol_id not in candidate mol_df'
    rows = Q.loc[P.query_spec_id.values].reset_index(drop=True)
    rows['query_spec_id'] = P.query_spec_id.values; rows['mol_id'] = P.cand_mol_id.values
    rows['spec_id'] = np.arange(len(rows)); rows['group_id'] = rows.spec_id.values; rows['dset'] = 'casmipairs'
    rows.drop(columns=['query_spec_id']).to_pickle(os.path.join(out, 'spec_df.pkl'))
    rows[['spec_id', 'mol_id', 'group_id']].to_csv(os.path.join(out, 'split', 'test_ids.csv'), index=False)
    for f in ('train_ids.csv', 'val_ids.csv', 'secondary_ids.csv'):
        pd.DataFrame(columns=['spec_id', 'mol_id', 'group_id']).to_csv(os.path.join(out, 'split', f), index=False)
    idx = P.copy(); idx['spec_id'] = rows.spec_id.values; idx.to_csv(os.path.join(out, 'pairs_index.csv'), index=False)
    print('pairs', len(rows), 'queries', P.query_spec_id.nunique(), 'candidates', P.cand_mol_id.nunique(), flush=True)


def score(cfg, ckpt, out, cdir, cfrag, scores_csv):
    import torch as th
    os.environ.setdefault('WANDB_MODE', 'disabled')
    from fragnnet.runner import load_config, init_dataset, init_dataloader
    from fragnnet.utils.setup_utils import get_model_cls
    R = '/root/autodl-tmp/fgn/ext/fragnnet'
    C = load_config(os.path.join(R, 'config', 'template.yml'), cfg, None)
    C.update(spec_fp=os.path.join(out, 'spec_df.pkl'), mol_fp=os.path.join(cdir, 'mol_df.pkl'), split_dp=os.path.join(out, 'split'), frag_dp=cfrag)
    C['dynamic_batch_sampler'] = False; C['eval_batch_size'] = int(os.environ.get('FGN_BS', '64')); C['num_workers'] = 4
    ds = init_dataset(C, splits=['test'])[0]; dl = init_dataloader(ds, C)
    model = get_model_cls(C['model_type'])(**C)
    sd = th.load(ckpt, map_location='cpu', weights_only=False)['state_dict']; missing = model.load_state_dict(sd, strict=False)
    print('state dict missing/unexpected', len(missing.missing_keys), len(missing.unexpected_keys), flush=True)
    dev = th.device('cuda'); model = model.to(dev).eval()
    from fragnnet.utils.misc_utils import to_device
    recs = []
    with th.inference_mode():
        for bi, b in enumerate(dl):
            if bi == 0: print('batch keys', sorted(k for k in b.keys()), flush=True)
            key = next(k for k in ('spec_id', 'spec_ids', 'spec_spec_id', 'group_id') if k in b)
            ids = b[key].cpu().numpy() if hasattr(b[key], 'cpu') else np.asarray(b[key])
            b = to_device(b, dev, non_blocking=False)
            o = model.inference_with_ground_truth_step(b, split='test')
            cols = {k: v.detach().float().cpu().numpy() for k, v in o.items() if hasattr(v, 'shape') and v.ndim == 1 and v.shape[0] == len(ids)
                    and k.startswith(('cos', 'jss', 'true_oos'))}
            recs.append(pd.DataFrame(dict(spec_id=ids, **cols)))
            if bi % 200 == 0: print('batch', bi, '/', len(dl), flush=True)
    S = pd.concat(recs, ignore_index=True)
    idx = pd.read_csv(os.path.join(out, 'pairs_index.csv')); S = idx.merge(S, on='spec_id', how='left')
    S.to_csv(scores_csv, index=False); print('scored', len(S), 'columns', [c for c in S.columns if c not in idx.columns], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'make': make(*sys.argv[2:6])
    elif sys.argv[1] == 'score': score(*sys.argv[2:8])
