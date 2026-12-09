"""Combine two already-frozen head votes without looking at query identities."""

from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP49 = ROOT/'exp49'
EXP53 = ROOT/'exp53'
PANELS = dict(rypar=ROOT/'exp03/panel', ciead=ROOT/'exp03/panel/ciead',
              myco=ROOT/'exp07/myco_panel', mfsa=ROOT/'exp29')
sys.path.insert(0,str(EXP49))
from ensemble import FAMILIES, policy


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def freeze(path, item):
    data = (json.dumps(item, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode('utf8')
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f'Frozen bytes differ in {path}')
        return
    temp = path.with_suffix('.partial.json')
    temp.write_bytes(data)
    temp.replace(path)


def validate(path, expected, recorded):
    observed = digest(path)
    if observed != expected:
        raise ValueError(f'Source changed: {path}')
    recorded[path.relative_to(ROOT).as_posix()] = observed
    return path


def exp49(panel, recorded):
    if panel=='mfsa':
        path = EXP49/'mfsa/decisions.json'
        info = read(EXP49/'mfsa/freeze.json')
        ready = read(validate(path,info['decisions'],recorded))
        return ready['native'], ready['observed_25'], ready['observed_25'],ready['donor_25']
    folder = EXP49/'wide'
    cert = read(folder/'feature_freeze.json')
    info = cert['panels'][panel]
    validate(EXP49/'PROTOCOL.md', cert['protocol'], recorded)
    expected = read(ROOT/f'exp23/{panel}_official.json')['policies']['ice_tail']
    validate(ROOT/f'exp19/competition_candidate/parity/{panel}_head_tail.csv', expected['lists_sha256'], recorded)
    base = read(validate(folder/f'{panel}_lists.json',info['lists'],recorded))
    matrix = pd.read_parquet(validate(folder/f'{panel}_features.parquet',info['output'],recorded))
    variants = {'all':FAMILIES, 'portable':['forward','dreams']}
    changes = {arm:{} for arm in variants}
    for mid, group in matrix.groupby('molecule_id',sort=True):
        keys = group.metric_key.tolist()
        ranks = group.native_rank.to_numpy()
        prior = np.where(ranks>0,np.log(26/np.maximum(ranks,1)),0.)
        q = SimpleNamespace(native=base[mid],keys=keys,ranks=ranks)
        for arm, names in variants.items():
            util = np.column_stack([prior,group[names].to_numpy()])@np.array([1.]+[.7]*len(names))
            new = policy(q,util)
            if new[:1] != q.native[:1]:
                winner = new[0]
                if winner not in q.native[:5]:
                    raise ValueError('Exp49 changed more than its native head')
                changes[arm][mid] = winner
    return base,changes['all'],changes['portable'],{}


def union(a,b,priority=False):
    return a or b if a==b or a is None or b is None or priority else None


def proposal(record, second, portable, portable_donor, protected):
    first = record['actual'] if not protected else None
    donor = record['donor'] if not protected else None
    joint = union(first,second)
    return dict(
        protected=protected, frnet=first, exp49=second, joint=joint, frnet_priority=union(first,second,True),
        donor_frnet=donor, joint_donor=union(donor,second), exp49_global_guard=None if protected else second,
        joint_global_guard=None if protected else joint,
        portable=portable, joint_portable=union(first,portable), joint_portable_donor=union(donor,portable),
        portable_donor=portable_donor,
    )


def main():
    sources = {}
    all_lists = {}
    seals = read(EXP53/'freeze.json')
    validate(EXP53/'PROTOCOL.md',seals['protocol'],sources)
    validate(EXP53/'replicate.py',seals['code'],sources)
    for panel, folder in PANELS.items():
        spec = seals['sources'][panel]
        data = read(validate(EXP53/f'{panel}_blind.json',spec['output'],sources))
        validate(folder/'blind/casmi_blind_panel.parquet',spec['input'],sources)
        base, all_winners, portable, port_donor = exp49(panel,sources)
        if len(data)!=spec['n'] or {mid:row['native'] for mid,row in data.items()}!=base:
            raise ValueError(f'The frozen native lists differ for {panel}')
        decisions = {}
        for mid, row in data.items():
            choices = proposal(row,all_winners.get(mid),portable.get(mid),port_donor.get(mid),row['protected'])
            if any(winner and winner not in base[mid] for arm,winner in choices.items() if arm!='protected'):
                raise ValueError('A vote attempted to change native coverage')
            decisions[mid] = dict(native=base[mid],**choices)
        all_lists[panel] = decisions
        print(panel,len(data),sum(row['frnet'] is not None for row in decisions.values()),
              sum(row['exp49'] is not None for row in decisions.values()),flush=True)
    path = HERE/'blind.json'
    freeze(path,all_lists)
    freeze(HERE/'freeze.json',dict(output=digest(path),inputs=sources,protocol=digest(HERE/'PROTOCOL.md'),
                                  code=digest(Path(__file__)),exp49_policy_code=digest(EXP49/'ensemble.py')))


if __name__=='__main__':
    main()
