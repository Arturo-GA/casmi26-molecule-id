"""Rank archived MINE windows with original and donor spectra, then seal."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors

from cohort import HERE, ROOT, PANELS, OFFSETS, digest, donor, dump, entries, read
from retrieve import OUT, mass_code


sys.path[:0] = [str(ROOT / 'exp09/runtime'), str(ROOT / 'baseline')]
from metric_key import metric_key

RDLogger.DisableLog('rdApp.*')
BASE = ROOT / 'exp19/competition_candidate/parity'
OLD = ROOT / 'exp18/mfsa_panel'
ARMS = ('cfm', 'donor_cfm', 'full1', 'donor_full1', 'mass')
rank_key = lru_cache(maxsize=8000)(metric_key)


def baselines(panel):
    if panel == 'mfsa':
        path = ROOT / 'exp29/local_control/full1_pool_top25.csv'
        receipt = path.with_name('full1_freeze.json')
        verified = read(receipt)['artifacts'][path.name]
    else:
        path = BASE / f'{panel}_head_tail.csv'
        receipt = ROOT / f'exp23/{panel}_official.json'
        verified = read(receipt)['policies']['ice_tail']['lists_sha256']
    assert digest(path) == verified
    source = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    return {mid: smiles.split(';') if smiles else [] for mid, smiles in source.items()}, [receipt, path]


def choose_scan(scans, case):
    def order(sid):
        values = np.asarray(scans.loc[sid, 'collision_energy_ev'], dtype=float).reshape(-1)
        finite = values[np.isfinite(values)]
        return abs(float(finite.mean()) - 20) if finite.size else np.inf, sid

    return scans.loc[min(case['views'], key=order)]


def peaks(mz, intensity, precursor):
    mz, intensity = np.asarray(mz), np.asarray(intensity)
    if not len(mz) or intensity.max() <= 0:
        return np.empty((0, 2))
    eligible = np.flatnonzero((mz >= 30.) & (mz < precursor - .5) & (intensity >= .01*intensity.max()))
    ordering = np.lexsort((mz[eligible], -intensity[eligible]))
    selected = eligible[ordering[:80]]
    selected = selected[np.argsort(mz[selected])]
    root = np.sqrt(intensity[selected])
    norm = np.linalg.norm(root)
    return np.column_stack((mz[selected], root / norm)) if norm else np.empty((0, 2))


def align(a, b):
    if not len(a) or not len(b):
        return 0., 0
    ai, bi = np.nonzero(np.abs(a[:, None, 0] - b[None, :, 0]) <= .02)
    products = a[ai, 1] * b[bi, 1]
    used_a, used_b = set(), set()
    value = 0.
    for index in np.argsort(-products, kind='stable'):
        l, r = int(ai[index]), int(bi[index])
        if l not in used_a and r not in used_b:
            used_a.add(l)
            used_b.add(r)
            value += float(products[index])
    return round(value, 8), len(used_a)


def records(case):
    path = OUT / f'{mass_code(case)}.json.gz'
    if not path.exists():
        return None
    receipt = read(path.with_suffix('.receipt.json'))
    raw = gzip.decompress(path.read_bytes())
    assert sha256(raw).hexdigest() == receipt['response_sha256']
    return json.loads(raw)


@lru_cache(maxsize=1)
def fp():
    from score_fpnet import BITS, chem
    return np.load(BITS, allow_pickle=False), chem


@lru_cache(maxsize=4000)
def fingerprint(smiles):
    bits, chem = fp()
    normalized = chem.standardize_smiles(smiles)
    vector = chem.raw_fingerprint(normalized) if normalized else None
    return np.flatnonzero(vector[bits]) if vector is not None else None


def window(task):
    case, real, null, original, logits, donor_logits = task
    response = records(case)
    counts = Counter(raw_rows=len(response or []))
    groups = {}
    mode = 'Positive' if OFFSETS[case['adduct']] > 0 else 'Negative'
    for row in response or []:
        smiles = row['SMILES']
        if not smiles or '.' in smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or Chem.GetFormalCharge(mol):
            continue
        mass = Descriptors.ExactMolWt(mol)
        ppm = (mass / case['mass'] - 1) * 1e6
        if abs(ppm) > 10:
            continue
        identity = rank_key(smiles)
        if not identity:
            continue
        counts['valid_rows'] += 1
        meta = groups.setdefault(identity, {'aliases': set(), 'mass': mass, 'has_cfm': False, 'arms': {}, 'ids': set()})
        for alias in (row.get('Inchikey'), Chem.MolToInchiKey(mol)):
            if alias:
                meta['aliases'].add(alias[:14])
        if row.get('MINE_id') is not None:
            meta['ids'].add(row['MINE_id'])
        source = (row.get('Spectra') or {}).get(mode, {})
        measured = [peaks(*np.asarray(values, dtype=float).T, mass+OFFSETS[case['adduct']])
                    for values in source.values() if values]
        measured = [s for s in measured if len(s)]
        meta['has_cfm'] |= bool(measured)
        order = {'mass': (-abs(round(ppm, 8)), 0)}
        if measured and real is not None and len(real):
            order['cfm'] = max(align(real, s) for s in measured)
        if measured and null is not None and len(null):
            order['donor_cfm'] = max(align(null, s) for s in measured)
        if logits is not None:
            columns = fingerprint(smiles)
            if columns is not None:
                order['full1'] = (round(float(logits[columns].sum(dtype=np.float64)), 8), 0)
                if donor_logits is not None:
                    order['donor_full1'] = (round(float(donor_logits[columns].sum(dtype=np.float64)), 8), 0)
        for arm, (score, matches) in order.items():
            best = (score, matches, smiles)
            if arm not in meta['arms'] or meta['arms'][arm] < best:
                meta['arms'][arm] = best
    for group in groups.values():
        group['aliases'] = sorted(group['aliases'])
        group['ids'] = sorted(group['ids'])
    ranks = {}
    for arm in ARMS:
        rows = [(key, *entry['arms'][arm]) for key, entry in groups.items() if arm in entry['arms']]
        rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
        ranks[arm] = rows
    unique = {rank_key(s) for s in original}
    choices = dict(cfm=one_place(ranks['cfm'], unique), donor_cfm=one_place(ranks['donor_cfm'], unique),
                   mass=mass_place(ranks['mass'], unique))
    return dict(case=case, original=original, available=response is not None, summary=dict(counts),
                candidates={key: {k: v for k,v in x.items() if k != 'arms'} for key,x in groups.items()},
                rankings=ranks, choices=choices)


def one_place(rows, base):
    if not rows:
        return None
    key, value, n, smiles = rows[0]
    margin = value - rows[1][1] if len(rows) > 1 else value
    if key in base or value < .65 or n < 4 or margin < .02:
        return None
    return [key, value, n, smiles]


def mass_place(rows, base):
    outside = [r for r in rows if r[0] not in base]
    if not outside or (len(outside) > 1 and outside[0][1] == outside[1][1]):
        return None
    return outside[0]


def blind_paths(manifest, inputs):
    scans = {}
    for panel in PANELS:
        spec = manifest['panels'][panel]
        path = ROOT / spec['path']
        assert digest(path) == spec['sha256']
        inputs.append(path)
        scans[panel] = pd.read_parquet(path).set_index('spectrum_id', drop=False)
        assert scans[panel].index.is_unique
    manifest_file = OLD / 'manifest.json'
    path = OLD / 'blind/casmi_blind_panel.parquet'
    assert digest(path) == read(manifest_file)['blind']['sha256']
    inputs.extend((path, manifest_file))
    scans['old_mfsa'] = pd.read_parquet(path).set_index('spectrum_id', drop=False)
    return scans


def attach_old(case, archive, inputs):
    # These two previously identified vouchers are used only in the exploratory arm.
    label_file = OLD / 'labels.json'
    if label_file not in inputs:
        inputs.append(label_file)
    source = read(label_file)
    assert digest(label_file) == read(OLD / 'manifest.json')['labels_sha256']
    mid = next(row['molecule_id'] for row in source if row['source_sample_id'] == case['id'])
    selected = archive[(archive.molecule_id == mid) & (archive.adduct == case['adduct'])]
    assert len(selected) and abs(float(selected.precursor_mz.median())-case['precursor']) < .005
    case['views'] = list(selected.index)
    case['donor'] = donor(case, entries('mfsa')[2])
    return case


def packs(spec, cohort, inputs):
    import torch
    from score_fpnet import BITS, CHECKPOINT, load_bank, view_items

    inputs.extend((BITS, CHECKPOINT))
    torch.set_num_threads(2)
    bank = load_bank()
    scans = blind_paths(cohort, inputs)
    base = {}
    for panel in PANELS:
        base[panel], sources = baselines(panel)
        inputs.extend(sources)

    @lru_cache(maxsize=100)
    def full1(panel, mid):
        views = scans[panel].loc[scans[panel].molecule_id.eq(mid)].sort_index()
        a, b = view_items(views)
        return .5 * (bank.logits(a).mean(axis=0) + bank.logits(b).mean(axis=0))

    def extract(panel, role):
        if not role:
            return None, None
        selected = choose_scan(scans[panel], role)
        vectors = peaks(selected.ms2_mzs, selected.ms2_normalized_intensities, selected.precursor_mz)
        return vectors, full1(panel, selected.molecule_id)

    unique = {}
    for case in spec['primary'] + spec['known']:
        panel, mid = case['panel'], case['id']
        novel_voucher = panel == 'mfsa' and mid.startswith('DA')
        which = 'old_mfsa' if novel_voucher else panel
        if novel_voucher:
            case = attach_old(dict(case), scans[which], inputs)
        spectra, logits = extract(which, case) if case['views'] else (None, None)
        control, donor_logits = extract(panel, case['donor'])
        unique[(panel, mid)] = (case, spectra, control, base[panel].get(mid, []), logits, donor_logits)
    return unique


def main():
    assert rdBase.rdkitVersion == '2026.03.3'
    cohort_file, request_file, retrieval = [HERE / name for name in ('cohort.json', 'requests.json', 'retrieval.json')]
    cohort, spec, status = map(read, (cohort_file, request_file, retrieval))
    assert spec['cohort'] == digest(cohort_file) and status['requests'] == digest(request_file)
    assert set(status['results']) == set(spec['masses'])
    inputs = [cohort_file, request_file, retrieval, HERE/'PROTOCOL.md', Path(__file__)]
    for peak, receipt in status['results'].items():
        if 'archive_sha256' in receipt:
            path = OUT / f'{peak}.json.gz'
            assert digest(path) == receipt['archive_sha256']
            inputs.extend((path, path.with_suffix('.receipt.json')))
    selections = packs(spec, cohort, inputs)
    outputs = {}
    with ProcessPoolExecutor(max_workers=2) as executor:
        for identity, result in zip(selections, executor.map(window, selections.values()), strict=True):
            panel, mid = identity
            path = HERE / 'ranked' / f'{panel}_{mid}.json.gz'
            path.parent.mkdir(exist_ok=True)
            data = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
            path.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
            outputs[path.name] = digest(path)
            print(panel, mid, len(result['candidates']), len(result['rankings']['cfm']),
                  {k: v[0] if v else None for k, v in result['choices'].items()}, flush=True)
    dump(HERE/'freeze.json', {'inputs': {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
                             'outputs': outputs, 'rdkit': rdBase.rdkitVersion})


if __name__ == '__main__':
    main()
