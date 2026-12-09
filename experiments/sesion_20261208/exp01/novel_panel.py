"""Transfer the frozen whole-molecule simulators to anonymous acquisitions."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from catalogues import load_lotus, prepare_ice
from evaluate import metric_mapping
from retrieve import REPO, make_queries, rank_catalogue


ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    'rypar': ROOT / 'exp03/panel/blind',
    'ciead': ROOT / 'exp03/panel/ciead/blind',
}
OUT = ROOT / 'exp01/results/novel'


def anonymous_queries(folder):
    path = folder / 'casmi_blind_panel.parquet'
    manifest = json.loads((folder / 'blind_manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError(f'Unexpected panel hash: {path}')
    fields = ['molecule_id', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(path, columns=fields).to_pylist()
    for row in rows:
        row['inchikey14'] = row.pop('molecule_id')
        row['normalized_smiles'] = None
    queries, _ = make_queries(rows, REPO)
    if len(queries) != manifest['molecules'] or len(rows) != manifest['spectra']:
        raise ValueError(f'Unexpected number of queries: {path}')
    return queries


def predict(panels):
    all_queries = {panel: anonymous_queries(folder) for panel, folder in panels.items()}
    for name, cats in [('lotus', {mode: load_lotus(mode) for mode in ('pos', 'neg')}),
                       ('ice', {'pos': prepare_ice()})]:
        for panel, queries in all_queries.items():
            scores = []
            rank_catalogue(queries, cats, scores.append)
            frame = pd.DataFrame(scores, columns=['molecule_id', 'smiles', 'mode', 'score'])
            by_mode = frame.groupby(['molecule_id', 'smiles', 'mode'], as_index=False).score.max()
            grouped = by_mode.groupby(['molecule_id', 'smiles'], as_index=False).score.mean()
            grouped.to_parquet(OUT / f'{panel}_{name}.parquet', index=False)
            print(panel, name, len(grouped), flush=True)


def shortlist(panels):
    for panel in panels:
        frames = {name: pd.read_parquet(OUT / f'{panel}_{name}.parquet') for name in ('lotus', 'ice')}
        mapping = metric_mapping(set().union(*(set(frame.smiles) for frame in frames.values())), REPO)
        ranks = {}
        for name, frame in frames.items():
            frame['metric_key'] = frame.smiles.map(mapping)
            frame = frame.dropna(subset=['metric_key']).sort_values(
                ['score', 'smiles'], ascending=[False, True], kind='stable')
            frame = frame.drop_duplicates(['molecule_id', 'metric_key']).sort_values(
                ['molecule_id', 'score', 'metric_key'], ascending=[True, False, True], kind='stable')
            frame['rank'] = frame.groupby('molecule_id').cumcount() + 1
            frame.to_parquet(OUT / f'{panel}_{name}_ranked.parquet', index=False)
            ranks[name] = {qid: part[part.score > 0] for qid, part in frame.groupby('molecule_id')}
        records = []
        for qid in sorted(set(ranks['lotus']) | set(ranks['ice'])):
            leaders = {}
            for name in ranks:
                group = ranks[name].get(qid)
                if group is None or group.empty:
                    continue
                first = group.iloc[0]
                leaders[name] = first
                if len(group) >= 2 and first.score >= .70 and first.score - group.iloc[1].score >= .10:
                    records.append((qid, name + '_margin', 1, first.smiles))
            if len(leaders) == 2 and leaders['lotus'].metric_key == leaders['ice'].metric_key:
                records.append((qid, 'agreement', 1, leaders['lotus'].smiles))
        pd.DataFrame(records, columns=['molecule_id', 'arm', 'rank', 'smiles']).to_parquet(
            OUT / f'{panel}_candidates.parquet', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['predict', 'shortlist'])
    parser.add_argument('--name')
    parser.add_argument('--blind-folder',type=Path)
    args = parser.parse_args()
    if bool(args.name) != bool(args.blind_folder):
        parser.error('--name and --blind-folder must be specified together')
    if args.name and not args.name.isalnum():
        parser.error('Panel name must be alphanumeric')
    OUT.mkdir(parents=True, exist_ok=True)
    panels = {args.name:args.blind_folder} if args.name else PANELS
    {'predict': predict, 'shortlist': shortlist}[args.step](panels)
