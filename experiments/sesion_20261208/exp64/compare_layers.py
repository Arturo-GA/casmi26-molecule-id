"""Freeze and evaluate three compositions of published CASMI layers."""

from collections import Counter
from hashlib import file_digest
from pathlib import Path
import json
import sys

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'exp23')]
from compare import PANELS, apply, key, rank, summarize

EXP23 = ROOT/'exp23'
EXP53 = ROOT/'exp53'
NATIVE = EXP53/'competition_candidate/native'
PARITY = ROOT/'exp19/competition_candidate/parity'
ARMS = ('frnet_tail','frnet_ice_tail','ice_tail_frnet')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seal(path,item):
    data = (json.dumps(item,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8')
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f'Frozen output changed: {path}')
        return
    stage = path.with_suffix('.partial.json')
    stage.write_bytes(data)
    stage.replace(path)


def pinned(path,record,expected=None):
    value = digest(path)
    if expected is not None and value!=expected:
        raise ValueError(f'Input changed: {path}')
    record[path.relative_to(ROOT).as_posix()] = value
    return path


def csv_keys(path,mapping):
    rows = pd.read_csv(path,keep_default_na=False,dtype=str)
    if not rows.molecule_id.is_unique:
        raise ValueError(f'Repeated query in {path}')
    result = {mid:[mapping[s] if s in mapping else key(s) for s in val.split(';') if s] for mid,val in rows.itertuples(index=False)}
    if any(not 1<=len(v)<=25 or None in v for v in result.values()):
        raise ValueError(f'Invalid lists in {path}')
    return result


def promoted(base,winner):
    if winner is None:
        return base
    if winner not in base:
        raise ValueError('FRNet must promote an existing candidate')
    return [winner]+[k for k in base if k!=winner]


def blind():
    sources = {}
    pinned(HERE/'PROTOCOL.md',sources)
    pinned(Path(__file__),sources)
    native_cert = read(pinned(NATIVE/'prediction_freeze.json',sources))
    fr_cert = read(pinned(EXP53/'freeze.json',sources))
    pinned(EXP53/'replicate.py',sources,fr_cert['code'])
    pinned(EXP53/'PROTOCOL.md',sources,fr_cert['protocol'])
    for file,sha in native_cert['code'].items():
        pinned(NATIVE.parent/file,sources,sha)
    full = {}
    for panel,(source,replay) in PANELS.items():
        rdir,sdir = ROOT/replay,ROOT/source
        audit = read(pinned(rdir/'replay_audit.json',sources))
        pinned(sdir/'blind/casmi_blind_panel.parquet',sources,audit['query_sha'])
        base_file = pinned(rdir/'replay_ranked.csv',sources,audit['final_sha'])
        ev_file = pinned(rdir/'frozen_candidate_evidence.parquet',sources)
        ev = pd.read_parquet(ev_file,columns=['smiles','metric_key']).drop_duplicates()
        if not ev.smiles.is_unique:
            raise ValueError('One candidate SMILES has conflicting identities')
        mapping = dict(zip(ev.smiles,ev.metric_key,strict=True))
        initial = csv_keys(base_file,mapping)
        exp19_cert = read(pinned(EXP23/f'{panel}_freeze.json',sources))
        pinned(EXP23/'PROTOCOL.md',sources,exp19_cert['protocol'])
        policy = read(pinned(EXP23/f'{panel}_blind.json',sources,exp19_cert['predictions']))
        official = read(pinned(EXP23/f'{panel}_official.json',sources))
        published = csv_keys(pinned(PARITY/f'{panel}_head_tail.csv',sources,official['policies']['ice_tail']['lists_sha256']),mapping)
        native_source = native_cert['panels'][panel]
        for n,h in native_source['inputs'].items():
            pinned(ROOT/n,sources,h)
        direct = read(pinned(NATIVE/f'{panel}_blind.json',sources,native_source['predictions']))
        after = read(pinned(EXP53/f'{panel}_blind.json',sources,fr_cert['sources'][panel]['output']))
        if any(set(x)!=set(initial) for x in (policy,published,direct,after)):
            raise ValueError('Query inventories differ')
        output = {}
        for mid,base in initial.items():
            votes = policy[mid]
            exp19 = apply(base,votes,'ice_tail')
            if exp19!=published[mid] or exp19!=after[mid]['native'] or direct[mid]['protected']!=after[mid]['protected']:
                raise ValueError(f'Input parity changed for {panel} {mid}')
            item = dict(baseline=base,exp19=exp19,ice=votes['ice'],protected=direct[mid]['protected'])
            for mode in ('actual','donor'):
                fr = direct[mid][mode] if not item['protected'] else None
                later = after[mid][mode] if not item['protected'] else None
                item[mode] = {'frnet_winner':fr,'frnet_after_winner':later,'frnet':promoted(base,fr),
                              'frnet_tail':apply(base,dict(ice=fr,tail=votes['tail']),'ice_tail'),
                              'frnet_ice_tail':apply(base,dict(ice=fr or item['ice'],tail=votes['tail']),'ice_tail'),
                              'ice_tail_frnet':promoted(exp19,later)}
                if any(len(item[mode][arm])>25 for arm in ARMS):
                    raise ValueError('Combined policy exceeded the top 25')
            output[mid] = item
        full[panel] = output
        print(panel,len(output),'official sequence parity',flush=True)
    path = HERE/'blind.json'
    seal(path,full)
    seal(HERE/'freeze.json',dict(blind=digest(path),inputs=sources))


def scores(table,arms,references):
    comparisons = {}
    for arm in arms:
        comparisons[arm] = {}
        for ref in references:
            rows = pd.DataFrame(dict(original_rank=table[f'{ref}_rank'],final_rank=table[f'{arm}_rank'],
                                     insertions=table[f'{arm}_list'].ne(table[f'{ref}_list'])))
            result = summarize(rows)
            result['first_gained'] = int((rows.original_rank.ne(1)&rows.final_rank.eq(1)).sum())
            result['first_lost'] = int((rows.original_rank.eq(1)&rows.final_rank.ne(1)).sum())
            comparisons[arm][ref] = result
    return comparisons


def evaluation():
    path = HERE/'blind.json'
    receipt = read(HERE/'freeze.json')
    if digest(path)!=receipt['blind'] or any(digest(ROOT/path)!=h for path,h in receipt['inputs'].items()):
        raise ValueError('Frozen lists or source hashes changed')
    blind = read(path)
    qc = read(ROOT/'exp03/panel/label_qc.json')
    omitted = {r['molecule_id'] for r in qc['exclude_from_sensitivity']}
    result, all_rows, conflicts = {},[],[]
    for panel,(source,_) in PANELS.items():
        labels = {r['molecule_id']:r for r in read(ROOT/source/'labels.json')}
        counts = Counter()
        for mid,item in blind[panel].items():
            rec = dict(panel=panel,mid=mid,name=labels[mid]['name'])
            truth = labels[mid]['truth_metric_key']
            comparisons = dict(baseline=item['baseline'],exp19=item['exp19'])
            for mode in ('actual','donor'):
                tr = item[mode]
                fr, ice, later = tr['frnet_winner'],item['ice'],tr['frnet_after_winner']
                counts[mode+'_frnet_vote']+=bool(fr)
                counts[mode+'_frnet_after_vote']+=bool(later)
                counts[mode+'_agreement']+=bool(fr and ice and fr==ice)
                counts[mode+'_fallback']+=bool(not fr and ice)
                counts[mode+'_fallback_changes_head']+=bool(not fr and ice and ice!=item['baseline'][0])
                if fr and ice and fr!=ice:
                    counts[mode+'_conflict']+=1
                    conflicts.append(dict(panel=panel,mid=mid,name=rec['name'],mode=mode,frnet=fr,ice=ice,
                                          truth=truth,frnet_exact=fr==truth,ice_exact=ice==truth))
                comparisons.update({f'{mode}_{arm}':tr[arm] for arm in ('frnet',*ARMS)})
            for arm,values in comparisons.items():
                rec[f'{arm}_rank'] = rank(values,truth)
                rec[f'{arm}_list'] = ';'.join(values)
            all_rows.append(rec)
        result[panel] = dict(votes=dict(counts),labels_sha=digest(ROOT/source/'labels.json'))
    table = pd.DataFrame(all_rows)
    variants = [f'{mode}_{arm}' for mode in ('actual','donor') for arm in ('frnet',*ARMS)]
    for panel,rows in [('all',table),*table.groupby('panel'),('rypar_qc',table[table.panel.eq('rypar')&~table.mid.isin(omitted)])]:
        stats = scores(rows,['exp19',*variants],['baseline','actual_frnet','exp19'])
        for arm in ('frnet',*ARMS):
            key = 'actual_'+arm
            stats[key]['donor_counterpart'] = scores(rows,[key],['donor_'+arm])[key]['donor_'+arm]
        result.setdefault(panel,{})['comparisons'] = stats
    table.drop(columns=[c for c in table if c.endswith('_list')]).to_csv(HERE/'paired.csv',index=False)
    seal(HERE/'results.json',dict(freeze=digest(HERE/'freeze.json'),panels=result,conflicts=conflicts))
    for panel in (*PANELS,'all'):
        print(panel,{a:round(result[panel]['comparisons'][a]['baseline']['delta_mrr'],6) for a in ('actual_frnet','exp19',*[f'actual_{a}' for a in ARMS])},flush=True)


if __name__=='__main__':
    {'freeze':blind,'evaluate':evaluation}[sys.argv[1]]()
