"""Freeze and score blinded CASMI windows with the published SpecBridge model."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import csv
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = HERE/'pilot_inputs.json'
SCORES = HERE/'blind_scores.json'
RECORD = HERE/'blind_freeze.json'
SOURCE = HERE/'source/SpecBridge_document-d47429b6b6b650180da20faec698774e6a0df0ba'
WEIGHTS = HERE/'weights/SpecBridge_MSGYM_checkpoint.pt'
CHEM = HERE/'weights/chemberta'
BACKBONE = ROOT/'exp43/published_backbone.py'
EXP19 = ROOT/'exp19/run/blind'
MAX_PEAKS = 128
PANELS = {
    'rypar': (ROOT/'exp03/panel', ROOT/'exp03/base531/results'),
    'ciead': (ROOT/'exp03/panel/ciead', ROOT/'exp03/base531/ciead/results'),
    'myco': (ROOT/'exp07/myco_panel', ROOT/'exp07/base531/results'),
}
sys.path.insert(0, str(ROOT/'exp09/runtime'))
from metric_key import metric_key


canonical = lru_cache(maxsize=None)(metric_key)


def read(path):
    return json.loads(path.read_bytes())


def digest(path, algorithm='sha256'):
    with path.open('rb') as handle:
        return file_digest(handle, algorithm).hexdigest()


def write(path, data):
    content = (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf8')
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Frozen output changed: {path}')
        return
    temp = path.with_suffix('.partial.json')
    temp.write_bytes(content)
    temp.replace(path)


def scans(path):
    groups = defaultdict(list)
    fields = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    for row in pq.read_table(path, columns=fields).to_pylist():
        precursor = row['precursor_mz']
        if row['adduct'] != '[M+H]+' or precursor is None or not 0 < precursor <= 1000:
            continue
        mz = np.asarray(row['ms2_mzs'])
        intensity = np.asarray(row['ms2_normalized_intensities'])
        valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (mz <= 1000) & (intensity > 0)
        if valid.sum() < 3:
            continue
        peaks = sorted(zip(mz[valid], intensity[valid], strict=True), key=lambda x: (-x[1], x[0]))[:MAX_PEAKS]
        m, v = zip(*sorted(peaks), strict=True)
        groups[row['molecule_id']].append((row['spectrum_id'], float(precursor), m, (np.asarray(v) / max(v)).tolist()))
    return dict(groups)


def donors(groups):
    mass = {mid: median(scan[1] for scan in seq) for mid, seq in groups.items()}
    ids = sorted(groups, key=lambda mid: (mass[mid], mid))
    other = {}
    paired = len(ids) if len(ids) % 2 == 0 else max(0, len(ids) - 3)
    for at in range(0, paired, 2):
        a, b = ids[at:at+2]
        other.update({a: b, b: a})
    if len(ids) - paired == 3:
        a, b, c = ids[-3:]
        other.update({a: b, b: c, c: a})
    return {mid: [oid, abs(mass[mid] - mass[oid])] for mid, oid in other.items()}


def prepare():
    freeze = read(EXP19/'prediction_freeze.json')
    inputs = {str(x.relative_to(ROOT)): digest(x) for x in
              (HERE/'PROTOCOL.md', Path(__file__), EXP19/'prediction_freeze.json', ROOT/'exp09/runtime/metric_key.py')}
    out = {}
    for panel, (panel_root, base_root) in PANELS.items():
        qfile = panel_root/'blind/casmi_blind_panel.parquet'
        replay_file = base_root/'replay_ranked.csv'
        audit = read(base_root/'replay_audit.json')
        expected = {qfile: audit['query_sha'], replay_file: audit['final_sha']}
        for name in ('fresh_ranked.parquet', 'isdb_ranked.parquet', 'proposals.json', 'query_decisions.json'):
            expected[EXP19/panel/name] = freeze['panels'][panel]['files'][name]
        for file, checksum in expected.items():
            if digest(file) != checksum:
                raise ValueError(f'Frozen input changed: {file}')
            inputs[str(file.relative_to(ROOT))] = checksum
        with replay_file.open(encoding='utf8', newline='') as handle:
            base = {row['molecule_id']: [s for s in row['smiles'].split(';') if s] for row in csv.DictReader(handle)}
        candidates = {mid: {canonical(s): s for s in reversed(seq) if canonical(s)} for mid, seq in base.items()}
        for name in ('isdb_ranked.parquet', 'fresh_ranked.parquet'):
            for row in pq.read_table(EXP19/panel/name).to_pylist():
                if row['rank_low'] <= 5 and row['score'] > 0 and row['metric_key']:
                    candidates[row['molecule_id']].setdefault(row['metric_key'], row['smiles'])
        current = read(EXP19/panel/'proposals.json')
        for mid, s in current.items():
            candidates[mid].setdefault(canonical(s), s)
        decisions = read(EXP19/panel/'query_decisions.json')
        isdb = {r['molecule_id']: r['isdb_leader'] for r in decisions if r.get('isdb_leader')}
        grouped = scans(qfile)
        if not set(grouped) <= set(candidates) or any(None in pool for pool in candidates.values()):
            raise ValueError(f'Invalid input membership for {panel}')
        out[panel] = dict(base={mid: [canonical(s) for s in seq] for mid, seq in base.items()},
                          exp19={mid: canonical(s) for mid, s in current.items()},
                          pools=candidates, isdb=isdb, donor=donors(grouped),
                          coverage=dict(views=sum(map(len, grouped.values())), ids=len(grouped)))
        print(panel, len(grouped), sum(len(candidates[mid]) for mid in grouped), flush=True)
    write(PLAN, dict(inputs=inputs, panels=out))


def model(device):
    import torch

    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    sys.path.extend((str(HERE/'site'), str(SOURCE), str(ROOT/'exp43')))
    from published_backbone import DreaMS, DataFormatA
    from specbridge.models.mapper import DreamsToMolCondition

    info = read(HERE/'source/checkpoint_protocol.json')
    config = info['ssl_args'].copy()
    config['dformat'] = DataFormatA()
    cfg = info['adapter_args'].copy()
    cfg['random_mapper_init'] = True
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter]):
        payload = torch.load(WEIGHTS, mmap=True, weights_only=True, map_location='cpu')
    if payload['step'] != info['step']:
        raise ValueError('Published adapter step changed')
    restored = payload['model']
    reference = {key: None if isinstance(v, torch.nn.parameter.UninitializedParameter) else list(v.shape)
                 for key, v in restored.items()}
    if reference != info['adapter_shapes']:
        raise ValueError('Published adapter keys or shapes differ from ZIP metadata')
    ssl = DreaMS(SimpleNamespace(**config), include_ssl_heads=False)
    ssl.embed_dim = ssl.d_model
    mapper = DreamsToMolCondition(ssl, d_out=cfg['cond_dim'], mapper_hidden=cfg['mapper_hidden'],
                                  gaussian=not cfg['no_gaussian'], mol_space='chemberta',
                                  chemberta_model=str(CHEM), args=SimpleNamespace(**cfg), init_mol_from_scratch=True)
    mapper.load_state_dict(restored, strict=True)
    del payload, restored
    mapper.eval().to(device)
    for parameter in mapper.parameters():
        parameter.requires_grad_(False)
    return mapper


def encode_specs(mapper, groups, device):
    import torch
    from specbridge.eval.predict_smiles import collate_with_feature_id

    by_id = {}
    for mid, group in groups.items():
        batch = [dict(mz=torch.tensor(mz, dtype=torch.float32), intensity=torch.tensor(v, dtype=torch.float32),
                      feature_id=sid, title=sid, smiles='C', meta=dict(smi_key='C'))
                 for sid, _, mz, v in group]
        vectors = []
        for ex in batch:
            packed = collate_with_feature_id([ex], 2048, 32, 16, 8, 2048, seed=1234)
            meta = {k: v.to(device) if torch.is_tensor(v) else v for k,v in packed['meta'].items()}
            spec = mapper.spec(packed['spectra'].to(device), meta)
            location, _ = mapper.mapB(spec)
            vectors.append(torch.nn.functional.normalize(location, dim=-1).cpu()[0])
        by_id[mid] = torch.stack(vectors).mean(dim=0)
    return by_id


def rank_pool(pool, reference, embeddings):
    if not pool or reference is None:
        return []
    import torch

    keys = list(pool)
    matrix = torch.stack([embeddings[pool[k]] for k in keys])
    scores = matrix @ reference
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite SpecBridge similarity')
    return sorted(zip(keys, scores.tolist(), strict=True), key=lambda item: (-item[1], item[0]))


def score(device, threads):
    import torch

    plan = read(PLAN)
    if any(digest(ROOT/k) != value for k, value in plan['inputs'].items()):
        raise ValueError('Pilot inputs changed')
    if digest(WEIGHTS, 'md5') != '339c07093bc27979478ae228e1219a3b':
        raise ValueError('Published checkpoint MD5 does not match')
    torch.set_num_threads(threads)
    torch.manual_seed(1234)
    mapper = model(device)
    from specbridge.eval.predict_smiles import _canon_smi

    ranked = {}
    roots = sorted(PANELS)
    datafiles = [WEIGHTS, BACKBONE, HERE/'source/checkpoint_protocol.json', HERE/'source/mirror.zip'] + list(CHEM.glob('*'))
    with torch.inference_mode():
        for panel in roots:
            panel_root, _ = PANELS[panel]
            groups = scans(panel_root/'blind/casmi_blind_panel.parquet')
            part = plan['panels'][panel]
            unique = sorted({s for mid in groups for s in part['pools'][mid].values()})
            alias = {s: _canon_smi(s) for s in unique}
            canon = sorted(set(alias.values()))
            encoded = {}
            for start in range(0, len(canon), 32):
                batch = canon[start:start+32]
                emb = mapper._chemberta_embed(batch, device)
                emb = torch.nn.functional.normalize(emb, dim=-1).cpu()
                encoded.update(zip(batch, emb, strict=True))
            by_source = {s: encoded[k] for s, k in alias.items()}
            q = encode_specs(mapper, groups, device)
            ranked[panel] = {'actual': {}, 'donor': {}}
            for mid, query in q.items():
                pool = part['pools'][mid]
                ranked[panel]['actual'][mid] = rank_pool(pool, query, by_source)
                other = part['donor'].get(mid)
                ranked[panel]['donor'][mid] = rank_pool(pool, q[other[0]] if other else None, by_source)
            print(panel, len(encoded), len(q), flush=True)
    write(SCORES, ranked)
    receipt = dict(input_sha256=digest(PLAN), score_sha256=digest(SCORES),
                   model_files={str(p.relative_to(ROOT)): digest(p) for p in datafiles}, device=device, threads=threads)
    write(RECORD, receipt)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        score(args.device, args.threads)
