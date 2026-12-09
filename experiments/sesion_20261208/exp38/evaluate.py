"""Evaluate frozen production and control candidates against official panel identities."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from census import CATALOGUE, HERE, PANELS, ROOT, composition, digest, metric_key, OFFSETS, product, queries
from chemistry import clean, join, split


BASES = {'rypar':ROOT/'exp03/base531/results', 'ciead':ROOT/'exp03/base531/ciead/results',
         'myco':ROOT/'exp07/base531/results'}


def keys_by_query(path, name='metric_key'):
    rows = pq.read_table(path, columns=['molecule_id', name]).to_pylist()
    values = defaultdict(set)
    for row in rows:
        values[row['molecule_id']].add(row[name])
    return values


def topology(molecule):
    mol = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
        atom.SetNumRadicalElectrons(0)
    for bond in mol.GetBonds():
        bond.SetIsAromatic(False)
        bond.SetBondType(Chem.BondType.SINGLE)
    mol.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


@lru_cache(maxsize=100000)
def composition_sum(core, acyl):
    counts = Counter(dict(core))
    counts.update(dict(acyl))
    return tuple(sorted(counts.items()))


def packed_composition(row):
    return tuple(tuple(x) for x in row['composition'])


def exact_paths(ways, truth, molecule, parts):
    if molecule is None or not ways:
        return []
    formula = tuple(composition(molecule))
    structure = topology(molecule)
    matches = []
    for left,right,real,donor in ways:
        core, acyl = parts['cores'][left],parts['acyls'][right]
        if composition_sum(core['counts'],acyl['counts']) != formula:
            continue
        try:
            made = join(core['smiles'],acyl['smiles'])
        except (RuntimeError, ValueError):
            continue
        if topology(made) == structure and metric_key(Chem.MolToSmiles(made)) == truth:
            matches.append(dict(family=core['domain'],smiles=Chem.MolToSmiles(made),
                                supports=acyl['supports'],spectral=real,donor=donor))
    return matches


def winning_key(ways, parts, column, known):
    groups = defaultdict(list)
    for left,right,real,donor in ways:
        acyl = parts['acyls'][right]
        scores = dict(supports=acyl['supports'],spectral=real,donor=donor)
        if scores[column]:
            groups[scores[column]].append((parts['cores'][left],acyl))
    for score in sorted(groups,reverse=True):
        keys = set()
        for core,acyl in groups[score]:
            made = product(core['smiles'],acyl['smiles'])
            if made and made[0] not in known and abs(made[2]-core['mass']-acyl['mass']) < 1e-6:
                keys.add(made[0])
                if len(keys) > 1:
                    return None
        if keys:
            return next(iter(keys))
    return None


def old_pool(database, table, molecules):
    lists = pd.read_csv(table, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    assert set(lists.index) == set(molecules) and lists.index.is_unique
    items = {}
    for mid, row in lists.items():
        keys = []
        for smiles in row.split(';'):
            known = database.execute('SELECT k FROM metric WHERE s=?',(smiles,)).fetchone()
            keys.append(known[0] if known else metric_key(smiles))
        items[mid] = keys
    return items


def baseline_rank(row, truth):
    return row.index(truth)+1 if truth in row else 0


def finite_rr(rank):
    return 1 / rank if rank else 0.


def main():
    RDLogger.DisableLog('rdApp.*')
    freeze = json.loads((HERE/'freeze.json').read_bytes())
    assert freeze['source_sha'] == digest(CATALOGUE) and freeze['protocol'] == digest(HERE/'PROTOCOL.md')
    assert freeze['generator'] == digest(HERE/'census.py') and freeze['chemistry'] == digest(HERE/'chemistry.py')
    parts_path = HERE/'parts.json'
    assert freeze['parts_sha'] == digest(parts_path)
    parts = json.loads(parts_path.read_bytes())
    for row in parts['cores']+parts['acyls']:
        row['counts'] = packed_composition(row)
    official_source = set(pq.read_table(CATALOGUE,columns=['scorer_key'])['scorer_key'].to_pylist())
    mine = next(iter(json.loads((ROOT/'research_wide/standards_sources/mine_mass_coverage.json').read_bytes()).values()))
    mine_lookup = {(row['panel'],row['query']):bool(row['exact_matches']) for row in mine['queries']}
    original_mfsa = {r['truth_metric_key']:r['molecule_id'] for r in json.loads((ROOT/'exp18/mfsa_panel/labels.json').read_bytes())}
    reports = {}
    db_path = ROOT/'exp01/results/metric_keys.sqlite'
    with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True) as database:
        for name, folder in PANELS.items():
            out = HERE/f'{name}_blind.jsonl'
            assert digest(out) == freeze['panels'][name]['proposals_sha']
            rows = {r['molecule_id']:r for line in out.read_text(encoding='utf-8').splitlines() if (r:=json.loads(line))}
            labels = {r['molecule_id']:r for r in json.loads((folder/'labels.json').read_bytes())}
            assert labels.keys() == rows.keys()
            baseline = None
            other = {}
            if name in BASES:
                ranked = BASES[name]/'replay_ranked.csv'
                assert digest(ranked) == json.loads((BASES[name]/'replay_audit.json').read_bytes())['final_sha']
                baseline = old_pool(database,ranked,labels)
                for engine in ('lotus','ice'):
                    other[engine] = keys_by_query(ROOT/f'exp01/results/novel/{name}_{engine}_ranked.parquet')
            other['exp18'] = keys_by_query(ROOT/f'exp18/{name}/predictions.parquet')
            measured = queries(folder/'blind/casmi_blind_panel.parquet')
            results, tallies = [], Counter(queries=len(labels))
            net = {arm:Counter() for arm in ('supports','spectral','donor')} if baseline is not None else None
            for mid,label in labels.items():
                truth = label['truth_metric_key']
                row = rows[mid]
                ways = row['paths']
                metric_in_source = truth in official_source
                sample = label.get('source_sample_id',mid)
                prior = {engine: truth in table.get(mid,set()) for engine,table in other.items() if engine != 'exp18'}
                if name == 'mfsa':
                    prior['exp18'] = (truth in other['exp18'].get(original_mfsa[truth],set())
                                      if truth in original_mfsa else None)
                else:
                    prior['exp18'] = truth in other['exp18'].get(mid,set())
                prior['mine'] = mine_lookup.get((name,sample))
                source_unseen = not metric_in_source
                mol = clean(label['smiles'])
                matches = exact_paths(ways,truth,mol,parts) if source_unseen else []
                mass_hit = bool(matches)
                eligible_sites = list(split(mol)) if mol is not None else []
                masses = [s.precursor-OFFSETS[s.adduct] for s in measured[mid]]
                truth_mass = Descriptors.ExactMolWt(mol) if mol is not None else None
                mass_possible = truth_mass is not None and any(abs(m-truth_mass) <= truth_mass*1e-5 for m in masses)
                known_base = baseline_rank(baseline[mid],truth) if baseline is not None else None
                scores = {arm:max((candidate[arm] for candidate in matches),default=0.)
                          for arm in ('supports','spectral','donor')}
                tallies.update(truth_ester_in_domain=bool(eligible_sites),truth_source_unseen=source_unseen,
                               truth_mass_compatible=mass_possible,eligible_site_and_mass=bool(eligible_sites) and mass_possible,
                               exact_mass=mass_hit,exact_spectral=bool(scores['spectral']),exact_donor=bool(scores['donor']),
                               exact_both_simulators_absent=mass_hit and bool(baseline is not None) and not (prior['lotus'] or prior['ice']),
                               exact_outside_base=mass_hit and known_base == 0,exp18_covered=prior['exp18'] is not None,
                               mine_covered=prior['mine'] is not None,
                               truncated=row['diagnostic']['truncated'])
                if net is not None:
                    for arm,counters in net.items():
                        leader = winning_key(ways,parts,arm,official_source)
                        before = baseline[mid]
                        after = before[:24]+[leader] if leader and leader not in before else before
                        rank = baseline_rank(after,truth)
                        counters.update(proposed=bool(leader),changes=before!=after,rescued=known_base==0 and rank>0,
                                        lost=known_base>0 and rank==0)
                        counters['delta_mrr'] += (finite_rr(rank)-finite_rr(known_base))/len(labels)
                results.append(dict(molecule_id=mid,name=label['name'],sample=sample,truth=truth,in_source=metric_in_source,
                                    exact_mass=mass_hit,exact_scores=scores,exact_paths=matches,prior=prior,base_rank=known_base,
                                    motifs=sorted({d for d,*_ in eligible_sites}),mass_compatible=mass_possible,
                                    **row['diagnostic']))
            reports[name] = dict(tallies,policies=net,exact=[record for record in results if record['exact_mass']])
            (HERE/f'{name}_evaluated.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),
                                                       encoding='utf-8')
            print(name,dict(tallies),net,flush=True)
    (HERE/'results.json').write_text(json.dumps(reports,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
