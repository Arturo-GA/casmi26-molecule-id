"""Audit strictly monotone list cleanup against the public CASMI scorer."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METRIC = HERE / 'official_metric/casmi-mean-reciprocal-rank.ipynb'
PANELS = {
    'rypar': (ROOT / 'exp03/base531/results', ROOT / 'exp03/panel'),
    'ciead': (ROOT / 'exp03/base531/ciead/results', ROOT / 'exp03/panel/ciead'),
    'myco': (ROOT / 'exp07/base531/results', ROOT / 'exp07/myco_panel'),
}
COUNTERIONS = {'[Cl-]', '[Br-]', '[I-]', '[F-]', '[Na+]', '[K+]', '[Li+]',
               '[NH4+]', '[Ca+2]', '[Mg+2]', 'O=S(=O)([O-])[O-]'}
PROTON = 1.007276466621


def digest(path):
    with Path(path).open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def scorer():
    notebook = json.loads(METRIC.read_bytes())
    sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    source, = (s for s in sources if 'def canonicalize_smiles_to_ik14' in s)
    official = {}
    exec(compile(source, METRIC.name, 'exec'), official)
    official['install_dependencies']()
    return official


@lru_cache(maxsize=1)
def worker_context():
    return scorer()['canonicalize_smiles_to_ik14'], rdMolStandardize.TautomerEnumerator()


def identity(s):
    official, taut = worker_context()
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return s, (None, None, None, 0, 0)
    parts = len(Chem.GetMolFrags(mol))
    plain = Chem.MolToInchiKey(mol)[:14] or None
    charge = Chem.GetFormalCharge(mol)
    with_stereo = Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] if '@' in s or '\\' in s or '/' in s else None
    canonical = official(s) or None
    return s, (canonical, plain, with_stereo, parts, charge)


def native_candidates(folder, ids):
    e = folder / 'e004_candidate_inputs.json'
    tables = {}
    if e.is_file():
        evidence = json.loads(e.read_bytes())
        for field in ('fusion_overflow', 'base_tail'):
            if field in evidence:
                tables[field] = evidence[field]
    for name, path, field in (
            ('engine1', 'engine1_initial_verified.json', 'smiles'),
            ('engine2', 'eng_lists.json', 'smiles'),
            ('pubchem', 'pc_lists.json', 'pc'),
            ('virtual', 'vt_lists.json', 'smiles')):
        if (folder / path).is_file():
            table = json.loads((folder / path).read_bytes())
            tables[name] = {mid: entry[field] for mid, entry in table.items() if field in entry}
    for candidates in tables.values():
        if not set(candidates) <= ids:
            raise ValueError('Unexpected native query ID')
    return tables


def desalting(s, scans):
    """Only remove recognized counterions and require the matching neutral precursor."""
    mol = Chem.MolFromSmiles(s)
    pieces = Chem.GetMolFrags(mol, asMols=True)
    fragments = [Chem.MolToSmiles(part) for part in pieces]
    retain = [part for part, smi in zip(pieces, fragments, strict=True) if smi not in COUNTERIONS]
    if len(retain) != 1 or not any(atom.GetAtomicNum() == 6 for atom in retain[0].GetAtoms()):
        return ''
    neutral = rdMolStandardize.Uncharger().uncharge(retain[0])
    if Chem.GetFormalCharge(neutral):
        return ''
    exact = Descriptors.ExactMolWt(neutral)
    masses = [float(mz) + (PROTON if adduct == '[M-H]-' else -PROTON)
              for adduct, mz in scans if adduct in {'[M-H]-', '[M+H]+'}]
    if any(abs(mass - exact) <= mass * 1e-5 for mass in masses):
        return Chem.MolToSmiles(neutral)
    return ''


def lists(path):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert rows.molecule_id.is_unique
    return {mid: [s.strip() for s in ss.split(';') if s.strip()] for mid, ss in rows.itertuples(index=False)}


def occupancy(pred, identities):
    for mid, structures in pred.items():
        c = Counter({"invalid": 0, "duplicate": 0, "duplicate_different_plain": 0, "duplicate_same_smiles": 0})
        first = {}
        for s in structures:
            key, plain, stereo, fragments, charge = identities[s]
            c['multifragment'] += fragments > 1
            c['charged_net'] += charge != 0
            c['plain_vs_official'] += bool(plain and key and plain != key)
            c['stereo_vs_official'] += bool(stereo and key and stereo != key)
            if key is None:
                c['invalid'] += 1
            elif key in first:
                c['duplicate'] += 1
                _, alt, *_ = identities[first[key]]
                c['duplicate_different_plain'] += alt != plain
                c['duplicate_same_smiles'] += first[key] == s
            else:
                first[key] = s
        c['unfilled'] = 25 - len(structures)
        yield mid, list(first.values()), c


def evaluate(panel, workers):
    folder, source = PANELS[panel]
    base = folder / 'replay_ranked.csv'
    query = source / 'blind/casmi_blind_panel.parquet'
    receipt_path = folder / 'replay_audit.json'
    if not base.is_file() or not receipt_path.is_file():
        print(f'{panel}: replay pending', flush=True)
        return
    receipt = json.loads(receipt_path.read_bytes())
    if digest(base) != receipt['final_sha'] or digest(query) != receipt['query_sha']:
        raise ValueError('Replay input changed')
    pred = lists(base)
    stage_paths = sorted(folder.glob('submission_*.csv')) + [base]
    stages = {p.stem: lists(p) for p in stage_paths}
    official = scorer()
    relevant = sorted(set(s for frame in stages.values() for ss in frame.values() for s in ss))
    print(panel, len(pred), len(relevant), 'incumbent and stage SMILES', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        identities = dict(executor.map(identity, relevant, chunksize=2))
    stage_counts = {}
    for name, frame in stages.items():
        counters = [counts for _, _, counts in occupancy(frame, identities)]
        tally = Counter()
        for counts in counters:
            tally.update(counts)
            tally.update({f'lists_{c}': int(n > 0) for c, n in counts.items()})
        stage_counts[name] = dict(tally, lists=len(frame), occupied_slots=sum(map(len, frame.values())))

    query_scans = pd.read_parquet(query, columns=['molecule_id', 'adduct', 'precursor_mz'])
    scans = {mid: list(g[['adduct', 'precursor_mz']].itertuples(index=False, name=None))
             for mid, g in query_scans.groupby('molecule_id')}
    native = native_candidates(folder, set(pred))
    cleaned = {mid: ss or pred[mid] for mid, ss, _ in occupancy(pred, identities)}
    active = {mid for mid, ss in cleaned.items() if len(ss) < 25}
    candidates = set(s for pool in native.values() for mid in active for s in pool.get(mid, []))
    desalted = {mid: [desalting(s, scans[mid]) for s in pred[mid] if identities[s][3] > 1] for mid in pred}
    candidates.update(s for layer in desalted.values() for s in layer if s)
    unseen = sorted(candidates.difference(identities))
    if unseen:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            identities.update(executor.map(identity, unseen, chunksize=2))
    filled, with_desalt, source_counts, salt_added = {}, {}, {}, {}
    for mid, incumbent in cleaned.items():
        taken = {identities[s][0] for s in incumbent}
        pool = {}
        for name, table in native.items():
            added = {}
            if mid in active:
                for s in table.get(mid, []):
                    key = identities[s][0]
                    if key and key not in taken:
                        added.setdefault(key, s)
            source_counts.setdefault(name, {})[mid] = len(added)
            if name != 'virtual':
                for key, s in added.items():
                    pool.setdefault(key, s)
        filled[mid] = [*incumbent, *pool.values()][:25]
        keeps = {identities[s][0] for s in filled[mid]}
        salt = {identities[s][0]: s for s in desalted[mid] if s and identities[s][0]
                and identities[s][0] not in keeps}
        salt_added[mid] = min(len(salt), 25 - len(filled[mid]))
        with_desalt[mid] = [*filled[mid], *salt.values()][:25]

    blind = pd.DataFrame([
        dict(molecule_id=mid, after_dedup=';'.join(cleaned[mid]), after_fill=';'.join(filled[mid]),
             after_salt_fill=';'.join(with_desalt[mid]), negative=any(a == '[M-H]-' for a, _ in scans[mid]),
             desalted_precursor_compatible=sum(bool(s) for s in desalted[mid]), desalted_appended=salt_added[mid],
             **{name + '_distinct_available': pool[mid] for name, pool in source_counts.items()})
        for mid in pred])
    freeze_path = HERE / f'{panel}_cleanup_blind.csv'
    freeze_path.write_text(blind.to_csv(index=False, lineterminator='\n'), encoding='utf-8', newline='')
    labels = pd.read_json(source / 'labels.json').set_index('molecule_id')
    assert set(labels.index) == set(pred)
    labels['metric'] = labels.smiles.map(official['canonicalize_smiles_to_ik14'])
    assert labels['metric'].eq(labels.truth_metric_key).all()

    comparisons = {}
    for name, updated in [('dedup', cleaned), ('native_fill', filled), ('salt_fill', with_desalt)]:
        out = []
        for mid in pred:
            correct = labels.at[mid, 'metric']
            def rank(structures):
                return next((i for i, s in enumerate(structures, 1) if identities[s][0] == correct), 0)
            old, new = rank(pred[mid]), rank(updated[mid])
            if old and (not new or new > old):
                raise ValueError('Strict cleanup lowered a prior hit')
            out.append((mid, old, new, pred[mid] != updated[mid]))
        matches = pd.DataFrame(out, columns=['molecule_id', 'before', 'after', 'changed']).merge(
            blind[['molecule_id', 'negative']], validate='one_to_one')
        full_score = official['score'](labels.reset_index()[['molecule_id', 'smiles']],
            pd.DataFrame([(mid, ';'.join(ss)) for mid, ss in updated.items()], columns=['molecule_id', 'smiles']),
            'molecule_id')
        summary = {}
        for group, frame in [('all', matches), ('negative', matches[matches.negative])]:
            old = 1 / frame.before.replace(0, np.inf)
            new = 1 / frame.after.replace(0, np.inf)
            summary[group] = dict(n=len(frame), changed=int(frame.changed.sum()),
                rescued=int((frame.before.eq(0) & frame.after.gt(0)).sum()),
                compressed_existing_hits=int((frame.before.gt(0) & frame.after.lt(frame.before)).sum()),
                worsened=0, baseline_mrr=float(old.mean()), output_mrr=float(new.mean()),
                delta_mrr=float((new-old).mean()))
        assert np.isclose(summary['all']['output_mrr'], full_score)
        comparisons[name] = summary
    report = dict(official_nb_sha256=digest(METRIC), blind_sha256=digest(freeze_path),
        replay_sha256=digest(base), query_sha256=digest(query), stages=stage_counts,
        comparisons=comparisons, lists_with_capacity=len(active),
        native_distinct_before_cap={k: dict(total=sum(v.values()), lists=sum(x > 0 for x in v.values()))
                                    for k, v in source_counts.items()},
        native_added_slots=sum(len(filled[mid])-len(cleaned[mid]) for mid in pred),
        negative_lists=sum(any(a == '[M-H]-' for a, _ in row) for row in scans.values()),
        salt_precursor_compatible=sum(bool(s) for row in desalted.values() for s in row),
        salt_added_slots=sum(salt_added.values()))
    (HERE / f'{panel}_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'stages'}, indent=2), flush=True)


def plain_control(panel):
    folder, source = PANELS[panel]
    base = folder / 'replay_ranked.csv'
    query = source / 'blind/casmi_blind_panel.parquet'
    receipt = json.loads((folder / 'replay_audit.json').read_bytes())
    assert digest(base) == receipt['final_sha'] and digest(query) == receipt['query_sha']
    original = lists(base)
    labels = pd.read_json(source / 'labels.json').set_index('molecule_id')
    q = pd.read_parquet(query, columns=['molecule_id', 'adduct'])
    negative = set(q.loc[q.adduct.eq('[M-H]-'), 'molecule_id'])
    official = scorer()
    canonical = lru_cache(maxsize=10000)(official['canonicalize_smiles_to_ik14'])
    composition = lru_cache(maxsize=10000)(official['heavy_atom_composition'])

    @lru_cache(maxsize=10000)
    def plain(s):
        mol = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(mol)[:14] if mol is not None else None

    rows = []
    for mid, candidates in original.items():
        truth = labels.at[mid, 'smiles']
        target, direct, comp = canonical(truth), plain(truth), composition(truth)
        assert target == labels.at[mid, 'truth_metric_key']
        exact = next((rank for rank, s in enumerate(candidates, 1)
                      if composition(s) == comp and canonical(s) == target), 0)
        raw = next((rank for rank, s in enumerate(candidates, 1) if plain(s) == direct), 0)
        rows.append((mid in negative, exact, raw, target != direct))
    all_rows = pd.DataFrame(rows, columns=['negative', 'official', 'wrong_plain_rank', 'truth_key_changed'])
    result = {}
    for name, b in [('all', all_rows), ('negative', all_rows[all_rows.negative])]:
        result[name] = dict(n=len(b), truth_key_changed=int(b.truth_key_changed.sum()),
            official_hits=int(b.official.gt(0).sum()), wrong_plain_hits=int(b.wrong_plain_rank.gt(0).sum()),
            official_hits_missed_by_wrong_plain=int((b.official.gt(0) & b.wrong_plain_rank.eq(0)).sum()),
            same_rank=int(b.official.eq(b.wrong_plain_rank).sum()))
    (HERE / f'{panel}_plain_sensitivity.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--plain-control', action='store_true')
    args = parser.parse_args()
    if rdkit.__version__ != '2026.03.3':
        raise RuntimeError('Use the same RDKit version as official CASMI')
    if args.plain_control:
        plain_control(args.panel)
    else:
        evaluate(args.panel, args.workers)
