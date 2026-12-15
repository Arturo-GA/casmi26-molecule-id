"""Build the Kaggle CPU kernels that score bench candidates with the 0.520's ICE+GL forward models.

Question (Arturo, 3-dic): is bt_llr redundant with ICE+GL (ICEBERG + GLACIER, MassSpecGym weights) of the public
0.520? The bench does not contain ICE+GL, so the candidates are scored on Kaggle with the exact packages the 0.520
attaches (dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets: casmi26-iceberg / casmi26-glacier), on CPU
(Kaggle GPU quota exhausted until 5-dic 00:00 UTC).

Rows: ISO view (S2, truth-formula isomers) top-K by the ISO+ base (cache/base_isopub.npy), K = 20; truth in top-20
for >= 99.5 % of queries. Input = the same item construction as the 0.520 cell 36: ICE gets covered spectra
(positive [M+H]+ / [M+Na]+), GLACIER gets policy H1N1 (real [M+H]+ only when present, else [M+NH4]+ / [M-H2O+H]+
proxies relabelled as [M+H]+).
Shards (one private CPU kernel each, run in parallel): p (all P), f1a / f1b, f2a / f2b (halves), smoke (tiny).
Query order inside a shard is a seeded shuffle, so a budget stop leaves a random subsample.

    python kaggle_icegl/build.py            # writes kaggle_icegl/<shard>/{kernel.py,kernel-metadata.json,rows.json}
"""
import base64
import json
import lzma
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
os.environ.setdefault('V3CODE', str(EXP / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import iso_mask  # noqa: E402

K = 20
SEED = 20261203
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
SHARDS = {'smoke': dict(budget=900, threads=2), 'p': dict(budget=36000, threads=2),
          'f1a': dict(budget=36000, threads=2), 'f1b': dict(budget=36000, threads=2),
          'f2a': dict(budget=36000, threads=2), 'f2b': dict(budget=36000, threads=2)}


def select_rows():
    q, c, feats = B.load()
    mi = iso_mask(q, c)
    ci = c.loc[mi, ['qid', 'pid', 'smiles', 'is_truth']].reset_index(drop=True)
    bp = np.load(EXP / 'cache' / 'base_isopub.npy')
    assert len(bp) == len(ci), (len(bp), len(ci))
    ci['b'] = bp
    ci['rk'] = ci.groupby('qid').b.rank(ascending=False, method='first')
    ci = ci[ci.rk <= K].sort_values(['qid', 'rk']).reset_index(drop=True)
    pan = q.set_index('qid').panel
    ci['panel'] = pan.reindex(ci.qid).values
    return ci


def shard_qids(ci):
    rng = np.random.default_rng(SEED)
    out = {}
    for p in ['P', 'F1', 'F2']:
        qs = np.array(sorted(ci[ci.panel == p].qid.unique()))
        rng.shuffle(qs)
        out[p] = [int(x) for x in qs]
    f1 = out['F1']
    f2 = out['F2']
    return {'smoke': out['P'][:3] + f1[:3], 'p': out['P'], 'f1a': f1[0::2], 'f1b': f1[1::2], 'f2a': f2[0::2],
            'f2b': f2[1::2]}


def encode_rows(ci, qids):
    order = {qd: i for i, qd in enumerate(qids)}
    sub = ci[ci.qid.isin(order)].copy()
    sub['o'] = sub.qid.map(order)
    sub = sub.sort_values(['o', 'rk'])
    crc = np.array([zlib.crc32(s.encode()) for s in sub.smiles], np.int64)
    arr = np.column_stack([sub.qid.values.astype(np.int64), sub.pid.values.astype(np.int64), crc])
    blob = base64.b85encode(lzma.compress(arr.astype('<i8').tobytes(), preset=9)).decode()
    return sub, blob


def main():
    ci = select_rows()
    shards = shard_qids(ci)
    tmpl = (HERE / 'kernel_template.py').read_text(encoding='utf-8')
    for name, cfg in SHARDS.items():
        sub, blob = encode_rows(ci, shards[name])
        d = HERE / name
        d.mkdir(exist_ok=True)
        lines = [blob[i:i + 120] for i in range(0, len(blob), 120)]
        code = (tmpl.replace('__SHARD__', name).replace('__BUDGET__', str(cfg['budget']))
                .replace('__THREADS__', str(cfg['threads'])).replace('__NROWS__', str(len(sub)))
                .replace('__ROWS_B85__', '\n'.join(lines)))
        (d / 'kernel.py').write_text(code, encoding='utf-8', newline='\n')
        meta = dict(id=f'jarturo/casmi26-sigbench-icegl-{name}', title=f'casmi26-sigbench-icegl-{name}',
                    code_file='kernel.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=False, enable_tpu=False, enable_internet=False,
                    dataset_sources=['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', 'metric/rdkit-2026-3-3-wheel'],
                    competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                    kernel_sources=['jarturo/casmi26-sigbench-build'], model_sources=[],
                    docker_image_pinning_type='original', docker_image=DOCKER)
        (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        json.dump(dict(shard=name, k=K, seed=SEED, n_rows=len(sub), n_queries=len(shards[name]),
                       panels=sub.panel.value_counts().to_dict(), truth_rows=int(sub.is_truth.sum()),
                       kernel_bytes=len(code.encode())),
                  open(d / 'rows.json', 'w'), indent=1)
        print(name, len(sub), 'rows', len(shards[name]), 'queries', f'{len(code.encode()):,} B')


if __name__ == '__main__':
    main()
