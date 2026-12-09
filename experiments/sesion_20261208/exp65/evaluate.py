"""Evaluate sealed MINE lists, paired controls and catalogue novelty."""

from collections import Counter
from functools import lru_cache
import gzip
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

from cohort import HERE, ROOT, PANELS, digest, dump, read
from score import ARMS, OLD, rank_key


sys.path[:0] = [str(ROOT/'exp15'), str(ROOT/'research_wide')]
from audit_lists import scorer
from coverage_trace import INPUTS, CORE_MASS, heavy_composition, inventories


class Catalogues:
    def __init__(self):
        self.paths = {}

        def register(name):
            p = INPUTS / name
            self.paths[str(p.relative_to(ROOT).as_posix())] = digest(p)
            return p

        all_frames, extras = inventories(register)
        for p in extras:
            self.paths[p.relative_to(ROOT).as_posix()] = digest(p)
        self.frames = {name: (data.mass.to_numpy(), data.key.to_numpy(), data.smiles.to_numpy())
                       for name, data in all_frames.items() if name != 'main_pool_coconut'}
        self.pc = np.load(register('pc_ik14.npy'), mmap_mode='r', allow_pickle=False)
        self.mass = np.load(register(CORE_MASS), mmap_mode='r', allow_pickle=False)
        meta = read(register('tier_match.json'))
        assert len(self.pc) == len(self.mass) == meta['tier_rows']
        self.unmatched = len(self.pc) - meta['matched']

    def membership(self, smiles, metric, mass, aliases):
        result = []
        raw = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]
        candidates = set(aliases) | {raw, metric}
        aliases = {a.encode() for a in candidates if a}
        low, high = mass*.99999, mass*1.00001
        start, stop = self.mass.searchsorted([low, high])
        window = self.pc[start:stop]
        if any(np.any(window == key) for key in aliases):
            result.append('pc_core')
        comp = heavy_composition(smiles)
        for name,(masses, keys, structures) in self.frames.items():
            start, stop = masses.searchsorted([low, high])
            if (any(k in candidates for k in keys[start:stop]) or
                    any(heavy_composition(s) == comp and rank_key(s) == metric for s in structures[start:stop])):
                result.append(name)
        return sorted(result)


def official_rank(official, solution, mid, structures):
    if not structures:
        return 0
    submission = pd.DataFrame({'molecule_id': [mid], 'smiles': [';'.join(structures[:25])]})
    rr = official(solution, submission, 'molecule_id')
    return round(1/rr) if rr else 0


def ranked_position(rows, truth):
    for n,(key,value,matches,_) in enumerate(rows, 1):
        if key == truth:
            lower_ties = sum(score == value for _,score,_,_ in rows[:n-1])
            upper_ties = sum(score == value for _,score,_,_ in rows[n:])
            return {'rank': n, 'best': n-lower_ties, 'worst': n+upper_ties,
                    'score': value, 'matches': matches, 'candidate_count': len(rows)}
    return None


def rr(rank):
    return 1/rank if rank and rank <= 25 else 0.


def summarize(records):
    ret = dict(n=len(records), available=sum(r['retrieved'] for r in records),
               in_mine=sum(r['in_mine'] for r in records),
               with_cfm=sum(r['truth_cfm_available'] for r in records),
               truth_absent_catalogues=sum(not r['truth_sources'] for r in records),
               new_catalogue_truths=sum(r['in_mine'] and not r['truth_sources'] for r in records),
               donor_available=sum(r['donor'] is not None for r in records),
               base_hit=sum(bool(r['base_rank']) for r in records))
    tested = [r for r in records if r['base_rank'] is not None]
    ret['base_mrr25'] = float(np.mean([rr(r['base_rank']) for r in tested])) if tested else None
    ret['pure'] = {}
    for arm in ARMS:
        ret['pure'][arm] = dict(top25=sum(r['pure_official'][arm]>0 for r in records),
                                top25_complete_ties=sum(bool(r['rankings'][arm] and r['rankings'][arm]['worst']<=25)
                                                        for r in records),
                                mrr25=float(np.mean([rr(r['pure_official'][arm]) for r in records])) if records else None,
                                newly_ranked=[r['name'] for r in tested if not r['base_rank'] and r['pure_official'][arm]])
    ret['insertion'] = {}
    for arm in ('cfm','donor_cfm','mass'):
        rescue = [r for r in tested if not r['base_rank'] and r['after'][arm]]
        losses = [r for r in tested if r['base_rank'] and not r['after'][arm]]
        after = float(np.mean([rr(r['after'][arm]) for r in tested])) if tested else None
        ret['insertion'][arm] = dict(added=sum(r['added'][arm] is not None for r in tested),
                                    tail_replaced=sum(r['added'][arm] is not None and r['base_length']==25 for r in tested),
                                    rescues=[r['name'] for r in rescue], losses=[r['name'] for r in losses],
                                    mrr25=after, delta_mrr25=after-ret['base_mrr25'] if tested else None)
    return ret


def main():
    sealed = read(HERE/'freeze.json')
    assert all(digest(ROOT / path) == value for path,value in sealed['inputs'].items())
    assert all(digest(HERE/'ranked'/name) == value for name,value in sealed['outputs'].items())
    current_path = HERE/'current_freeze.json'
    current = read(current_path)
    assert all(digest(ROOT / path) == value for path,value in current['inputs'].items())
    queries = read(HERE/'requests.json')
    official = scorer()
    for field in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        official[field] = lru_cache(None)(official[field])
    catalogue = Catalogues()
    labels = {p: {r['molecule_id']:r for r in read(ROOT/folder/'labels.json')} for p,folder in PANELS.items()}
    for entry in read(OLD/'labels.json'):
        labels['mfsa'][entry['source_sample_id']] = entry
    previous38 = {p: {r['molecule_id'] for r in v['exact']} for p,v in read(ROOT/'exp38/results.json').items()}
    previous42 = {p: {r['molecule_id'] for r in v['any_supported_truth']}
                  for p,v in read(ROOT/'exp42/results.json').items()}
    records, current_records = {}, {}
    for path in sorted(sealed['outputs']):
        result = json.loads(gzip.decompress((HERE/'ranked'/path).read_bytes()))
        case = result['case']
        panel, mid = case['panel'], case['id']
        label = labels[panel][mid]
        truth = label['truth_metric_key']
        assert official['canonicalize_smiles_to_ik14'](label['smiles']) == truth
        solution = pd.DataFrame({'molecule_id': [mid], 'smiles': [label['smiles']]})
        old = result['original']
        historical = mid.startswith('DA')
        exact = result['candidates'].get(truth, {})
        sources = catalogue.membership(label['smiles'], truth, case['mass'], exact.get('aliases', []))
        applied, after = {}, {}
        base_rank = official_rank(official['score'], solution, mid, old) if not historical else None
        for arm,choice in result['choices'].items():
            if choice is None:
                applied[arm] = None
                after[arm] = base_rank
                continue
            key, value, n, smiles = choice
            item = result['candidates'][key]
            memberships = catalogue.membership(smiles, key, case['mass'], item['aliases'])
            applied[arm] = dict(key=key, score=value, matches=n, catalogues=memberships)
            after[arm] = official_rank(official['score'], solution, mid, old[:24] + [smiles]) if not historical else None
        pure, intervals = {}, {}
        for arm,ordered in result['rankings'].items():
            intervals[arm] = ranked_position(ordered, truth)
            pure[arm] = official_rank(official['score'], solution, mid, [entry[3] for entry in ordered[:25]])
            assert pure[arm] == (intervals[arm]['rank'] if intervals[arm] and intervals[arm]['rank'] <= 25 else 0)
        lookup = label['molecule_id']
        records[panel,mid] = dict(panel=panel, id=mid, name=label['name'], mass=case['mass'],
                                  donor=case['donor']['id'] if case['donor'] else None,
                                  donor_mass_difference=abs(case['donor']['mass'] - case['mass']) if case['donor'] else None,
                                  retrieved=result['available'], base_rank=base_rank, base_length=len(old),
                                  truth_sources=sources, in_mine=bool(exact), mine_ids=exact.get('ids', []),
                                  truth_cfm_available=bool(exact.get('has_cfm')), candidate_count=len(result['candidates']),
                                  truth_in_exp38=lookup in previous38[panel], truth_supported_exp42=lookup in previous42[panel],
                                  cfm_candidate_count=len(result['rankings']['cfm']),
                                  donor_cfm_candidate_count=len(result['rankings']['donor_cfm']), rankings=intervals,
                                  pure_official=pure, added=applied, after=after)
        if path in current['decisions']:
            new = current['decisions'][path]
            base = new['base']
            rank = base.index(truth) + 1 if truth in base else 0
            now = {}
            for arm,choice in new['choices'].items():
                if choice is None or 0 < rank <= 24:
                    now[arm] = rank
                else:
                    accepted = official_rank(official['score'], solution, mid, [choice[3]])
                    now[arm] = min(len(base)+1, 25) if accepted else 0
            current_records[panel,mid] = dict(records[panel,mid], base_rank=rank, base_length=len(base),
                                               after=now, added=new['choices'])
    known = {(r['panel'],r['id']) for r in queries['known']}
    primary = {(r['panel'],r['id']) for r in queries['primary']}
    records_for = lambda keys: [records[key] for key in sorted(keys)]
    novel = records_for(primary - known)
    controls = records_for(known)
    latest = [current_records[key] for key in sorted((primary-known)&current_records.keys())]
    packet = dict(freeze=digest(HERE/'freeze.json'), catalogue_sources=catalogue.paths,
                  pubchem_unindexed_rows=catalogue.unmatched, primary=summarize(novel),
                  primary_by_panel={p:summarize([r for r in novel if r['panel']==p]) for p in PANELS},
                  primary_cfm_paired=summarize([r for r in novel if r['cfm_candidate_count'] and r['donor_cfm_candidate_count']]),
                  primary_cfm_truth_scored=summarize([r for r in novel if r['rankings']['cfm'] and r['rankings']['donor_cfm']]),
                  current_freeze=digest(current_path), current=summarize(latest),
                  current_by_panel={p:summarize([r for r in latest if r['panel']==p]) for p in PANELS},
                  current_queries=latest,
                  primary_queries=novel, known_cases=controls, known_summary=summarize(controls),
                  overlap_with_historical=sorted(primary & known))
    dump(HERE/'evaluation.json', packet)
    print(json.dumps(packet['primary'],indent=2), flush=True)


if __name__ == '__main__':
    main()
