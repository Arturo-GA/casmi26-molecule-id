"""Blind scoring with ICEBERG product spectra after masking acyl-related ions."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
import sys

from ice_run import RUN, read, write
from index import EXP38, HERE, ROOT, cap, digest
from census import PANELS, PROTON, donor_map, queries
from score import compare_view

sys.path.insert(0,str(ROOT/'exp09/runtime'))
from run import merge_profiles


def main():
    frozen = read(RUN/'inputs_freeze.json')
    predicted = read(RUN/'profiles_freeze.json')
    assert frozen['protocol']==digest(HERE/'ICE.md')
    assert predicted['input']==digest(RUN/'inputs_freeze.json')
    assert predicted['profile_sha']==digest(RUN/'complete_profiles.json')
    profiles = read(RUN/'complete_profiles.json')
    parts = read(EXP38/'parts.json')
    assert frozen['parts_sha']==digest(EXP38/'parts.json')

    @lru_cache(None)
    def merged(smiles,mass):
        m,v = merge_profiles(profiles[smiles],mass)
        v = v*v
        if len(v):
            v /= v.max()
        return dict(mz=m,intensity=v,precursor=mass+PROTON,id=f'ICEBERG:{smiles}')

    hashes = {}
    for panel,src in PANELS.items():
        groupfile = RUN/f'{panel}_groups.jsonl'
        assert digest(groupfile)==frozen['panels'][panel]['sha256']
        by_query = queries(src/'blind/casmi_blind_panel.parquet')
        donors = donor_map(by_query)
        reports = {}
        counts = Counter()
        for line in groupfile.read_bytes().splitlines():
            group = json.loads(line)
            mid, candidates = group['molecule_id'], group['group']
            scores = defaultdict(dict)
            complete = bool(candidates) and all(profiles.get(row['smiles']) is not None for row in candidates)
            counts.update(queries=1,groups=bool(candidates),complete=complete)
            for row in candidates:
                wing = scores[row['key']]
                wing['acyl'] = max(wing.get('acyl',0.),*(v for _,v in row['views']))
            if complete:
                sights = {s.id:s for s in by_query[mid]}
                for row in candidates:
                    wing = scores[row['key']]
                    ref = merged(row['smiles'],row['mass'])
                    core = parts['cores'][row['core']]
                    core_mass = cap(core['smiles'])[1]+PROTON
                    acyl_mass = parts['acyls'][row['acyl']]['mass']
                    for sid,_ in row['views']:
                        test = compare_view(sights[sid],ref,core_mass,(acyl_mass,),True)
                        decoy = (compare_view(donors[sid],ref,core_mass,(acyl_mass,),True)
                                 if sid in donors else None)
                        for arm, item in (('real',test),('donor',decoy)):
                            if item is not None and (arm not in wing or item[0] > wing[arm][0]):
                                wing[arm] = [item[0],item[1],item[2],item[3]]
            counts.update(real=any('real' in row for row in scores.values()),
                          donor=any('donor' in row for row in scores.values()))
            reports[mid] = dict(complete=complete,scores=scores)
        out = RUN/f'{panel}_scores.json'
        write(out,reports)
        hashes[panel] = dict(counts,sha=digest(out))
        print(panel,dict(counts),flush=True)

    write(RUN/'prediction_freeze.json',dict(scores=hashes,profiles=digest(RUN/'profiles_freeze.json'),
                                           groups=digest(RUN/'inputs_freeze.json'),code=digest(HERE/'ice_score.py')))


if __name__=='__main__':
    main()
