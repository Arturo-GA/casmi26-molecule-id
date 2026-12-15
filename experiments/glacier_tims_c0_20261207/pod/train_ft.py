"""C0 pod: fine-tune GLACIER (ms-pred e2fc3a9 glacier.JointModel) from a checkpoint on the enveda-180 dataset.

  A / A2 : train_ft.py --data c0 --init <Z glacier.pt> --out runs/A --seed 0 --lr 2e-4 --batch-size 32 --max-hours 3
  AC     : train_ft.py --data c0 --init runs/A/runner.pt --out runs/AC --seed 0 --lr 1e-4 --batch-size 16 --max-hours 1.5
                       --contrastive --decoys io/decoys.hdf5
Run from the ms-pred checkout (data/spec_datasets/<data> is relative, as in the repository).

Same model, losses, optimizer (AdamW, lr schedule of the model), gradient clipping (5, by value), datasets and
loaders as src/ms_pred/glacier/train_joint.py and train_contr_joint.py, with the hyperparameters stored in the
checkpoint (= the MassSpecGym YAML). Changes (PROTOCOL 5), each checked here:
  - warm start: the model is built from the checkpoint's own hyper_parameters and loaded with strict=True;
  - learning rate and warmup from the command line (2e-4 / 1e-4, 1000 steps);
  - contrastive stage: contrastive weight 1, threshold 0.4 (joint_contr_finetune_msg.yaml), 5 decoys per spectrum and
    epoch from our same-formula map (c0_contr.py), fixed decoys for validation, as the repository;
  - the 7 adducts of the data and the instruments Orbitrap and QTOF declared (set_supported_conditions);
  - one GPU without DDP; loader workers from the command line (cgroup quota); no minimum epochs; wall-clock cap;
  - endpoint = lowest val_loss, validation twice per epoch, patience 3 checks.
Writes in --out: best.ckpt (Lightning), runner.pt (the best state_dict with exactly the key set and shapes of the
initial checkpoint plus the initial checkpoint's hyper_parameters: the format the casmi26-glacier runner loads with
strict=True), summary.json and lightning logs. --smoke: 20 steps on 20 batches, 5 validation batches, same outputs.
"""
import argparse
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CHO2]-', '[M+Na]+', '[M+NH4]+', '[M+Cl]-', '[M+K]+']
INSTRUMENTS = ['Orbitrap', 'QTOF']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--max-hours', type=float, required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--val-every', type=float, default=0.5)
    ap.add_argument('--contrastive', action='store_true')
    ap.add_argument('--decoys', default=None)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))      # c0_contr for the spawn workers

    import pandas as pd
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning import loggers as pl_loggers
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader
    import ms_pred.common as common
    from ms_pred.glacier.dataset import IntenDataset, TreeProcessor
    from ms_pred.glacier.joint_model import JointModel

    pl.seed_everything(a.seed, workers=True)
    c = torch.load(a.init, map_location='cpu', weights_only=True)
    sd0, hp_raw = c['state_dict'], dict(c['hyper_parameters'])
    hp = {k: v for k, v in hp_raw.items() if not str(k).startswith('_')}
    over = dict(lr=a.lr, warmup=a.warmup)
    if a.contrastive:
        over.update(contr_weight=1.0, contr_threshold=0.4, sk_tau=0.05, inten_weight=1.0, frag_weight=0.1)
    model = JointModel(**{**hp, **over})
    model.load_state_dict(sd0, strict=True)
    model.set_supported_conditions(ADDUCTS, INSTRUMENTS)
    n_par = sum(p.numel() for p in model.parameters())

    data_dir = common.get_data_dir(a.data)
    df = pd.read_csv(data_dir / 'labels.tsv', sep='\t')
    tr_i, va_i, _ = common.get_splits(df['spec'].values, data_dir / 'splits' / 'split.tsv')
    train_df, val_df = df.iloc[tr_i], df.iloc[va_i]
    magma_h5_path = data_dir / 'magma_outputs' / 'magma_tree_with_inten.hdf5'
    mh = common.HDF5Dataset(magma_h5_path)
    name_to_json = {Path(i).stem: i for i in mh.get_all_names()}
    tp = TreeProcessor(pe_embed_k=hp['pe_embed_k'], root_encode='graphormer', embed_elem_group=hp['embed_elem_group'],
                       multi_hop_max_dist=hp['multi_hop_max_dist'])
    kw = dict(magma_h5=magma_h5_path, magma_map=name_to_json, num_workers=a.workers, root_encode='graphormer',
              embed_elem_group=hp['embed_elem_group'], tree_processor=tp, datatype='HDF5')
    if a.contrastive:
        from c0_contr import C0ContrDataset
        assert a.decoys and Path(a.decoys).exists(), 'contrastive stage needs --decoys'
        train_ds = C0ContrDataset(train_df, num_decoys=5, pubchem_path=str(Path(a.decoys).resolve()), all_decoy_nums=20, **kw)
        val_ds = C0ContrDataset(val_df, num_decoys=5, pubchem_path=str(Path(a.decoys).resolve()), all_decoy_nums=20,
                                fix_decoys=True, **kw)
    else:
        train_ds = IntenDataset(train_df, **kw)
        val_ds = IntenDataset(val_df, **kw)
    assert train_ds.get_node_feats() == hp['node_feats'], (train_ds.get_node_feats(), hp['node_feats'])
    assert tp.get_edge_feats() == hp['edge_feats'], (tp.get_edge_feats(), hp['edge_feats'])
    collate = train_ds.get_collate_fn()
    ctx = 'spawn' if a.workers > 0 else None
    mk = lambda ds, shuf: DataLoader(ds, num_workers=a.workers, collate_fn=collate, shuffle=shuf, batch_size=a.batch_size,
                                     persistent_workers=a.workers > 0, multiprocessing_context=ctx)
    train_loader, val_loader = mk(train_ds, True), mk(val_ds, False)
    print(f'[c0] {out.name}: {n_par:,} params; train {len(train_ds)} trees ({len(train_df)} units), '
          f'val {len(val_ds)} trees ({len(val_df)} units); workers {a.workers}; contrastive {a.contrastive}', flush=True)

    lim = dict(limit_val_batches=5) if a.smoke else {}
    vt = pl.Trainer(accelerator='gpu', devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False, **lim)
    init_val = vt.validate(model, val_loader, verbose=False)[0]
    print(f'[c0] initial validation {init_val}', flush=True)

    ck = ModelCheckpoint(dirpath=str(out), filename='best', monitor='val_loss', mode='min', save_top_k=1, save_weights_only=False)
    es = EarlyStopping(monitor='val_loss', mode='min', patience=a.patience)
    if a.smoke:
        targs = dict(max_steps=20, limit_train_batches=20, limit_val_batches=5, val_check_interval=10, max_epochs=1)
    else:
        targs = dict(max_epochs=1000, min_epochs=0, max_time=timedelta(hours=a.max_hours), val_check_interval=a.val_every)
    tr = pl.Trainer(accelerator='gpu', devices=1, strategy='auto', callbacks=[es, ck], gradient_clip_val=5,
                    gradient_clip_algorithm='value', num_sanity_val_steps=0, enable_progress_bar=False,
                    logger=pl_loggers.CSVLogger(str(out), name='logs'), log_every_n_steps=50, **targs)
    tr.fit(model, train_loader, val_loader)
    fit_s = time.time() - t0

    best = ck.best_model_path
    assert best and Path(best).exists(), 'no best checkpoint was written'
    cb = torch.load(best, map_location='cpu', weights_only=False)
    sdb = cb['state_dict']
    missing = sorted(set(sd0) - set(sdb))
    extra = sorted(set(sdb) - set(sd0))
    assert not missing, missing[:5]
    sd_out = {k: sdb[k].detach().clone().contiguous() for k in sd0}
    bad = [k for k in sd0 if tuple(sd_out[k].shape) != tuple(sd0[k].shape) or sd_out[k].dtype != sd0[k].dtype]
    assert not bad, bad[:5]
    changed = sum(int(not torch.equal(sd_out[k], sd0[k])) for k in sd0)
    torch.save({'state_dict': sd_out, 'hyper_parameters': hp_raw,
                'source': f'C0 {out.name}: fine-tuned from {Path(a.init).name} (ms-pred e2fc3a9 train_ft.py), seed {a.seed}'},
               out / 'runner.pt')
    chk = torch.load(out / 'runner.pt', map_location='cpu', weights_only=True)
    m2 = JointModel(**{k: v for k, v in dict(chk['hyper_parameters']).items() if not str(k).startswith('_')})
    m2.load_state_dict(chk['state_dict'], strict=True)

    hist = []
    mc = sorted(out.glob('logs/version_*/metrics.csv'))
    if mc:
        m = pd.read_csv(mc[-1])
        if 'val_loss' in m:
            hist = m[m.val_loss.notna()][['step', 'epoch', 'val_loss']].to_dict('records')
    summ = dict(arm=out.name, init=str(a.init), seed=a.seed, lr=a.lr, warmup=a.warmup, batch_size=a.batch_size,
                workers=a.workers, contrastive=a.contrastive, smoke=a.smoke, params=n_par,
                train_trees=len(train_ds), val_trees=len(val_ds), train_units=len(train_df), val_units=len(val_df),
                init_val=init_val, best_val_loss=float(ck.best_model_score) if ck.best_model_score is not None else None,
                best_path=best, global_step=int(tr.global_step), epochs_done=int(tr.current_epoch),
                stopped_early=bool(es.wait_count >= a.patience), max_time_reached=bool(not a.smoke and fit_s >= a.max_hours * 3600 - 120),
                fit_seconds=round(fit_s, 1), seconds=round(time.time() - t0, 1),
                max_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), extra_keys_dropped=extra,
                tensors_changed=changed, tensors=len(sd0), val_history=hist)
    (out / 'summary.json').write_text(json.dumps(summ, indent=1, default=str), encoding='utf-8')
    print(f"[c0] done {out.name}: best val_loss {summ['best_val_loss']} at {best}; steps {summ['global_step']}; "
          f"{summ['tensors_changed']}/{summ['tensors']} tensors changed; {summ['seconds']} s", flush=True)


if __name__ == '__main__':
    main()
