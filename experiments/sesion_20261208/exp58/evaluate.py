"""Evaluate the predeclared head-only combinations after their blind freeze."""

from collections import Counter
from statistics import mean

import numpy as np
import pandas as pd

from freeze import HERE, ROOT, PANELS, digest, freeze, read
from scaffold_sensitivity import family


ARMS = ('frnet','exp49','joint','frnet_priority','donor_frnet','joint_donor',
        'exp49_global_guard','joint_global_guard','portable','joint_portable','joint_portable_donor')


def rank(sequence,key):
    return sequence.index(key)+1 if key in sequence else 0


def promote(sequence,key):
    if key is None:
        return sequence
    index = sequence.index(key)
    return [key,*sequence[:index],*sequence[index+1:]]


def rr(rank):
    return 1/rank if rank else 0.


def metric(rows, arm, baseline='native'):
    old = [r['ranks'][baseline] for r in rows]
    new = [r['ranks'][arm] for r in rows]
    return dict(n=len(rows),top1=new.count(1),top25=sum(bool(v) for v in new),mrr=mean(map(rr,new)),
                delta_mrr=mean(rr(b)-rr(a) for a,b in zip(old,new,strict=True)),
                gains_top1=[r['name'] for r,a,b in zip(rows,old,new,strict=True) if b==1 and a!=1],
                losses_top1=[r['name'] for r,a,b in zip(rows,old,new,strict=True) if a==1 and b!=1],
                rescues=sum(a==0 and b!=0 for a,b in zip(old,new,strict=True)),
                losses=sum(a!=0 and b==0 for a,b in zip(old,new,strict=True)),
                changed_heads=sum(r['heads'][arm]!=r['heads'][baseline] for r in rows))


def bootstrap(rows, subject, base):
    by_scaffold = {}
    for row in rows:
        items = by_scaffold.setdefault(row['scaffold'], [0.,0])
        items[0] += rr(row['ranks'][subject])-rr(row['ranks'][base])
        items[1] += 1
    groups = np.array(list(by_scaffold.values()))
    draws = np.random.default_rng(58001).integers(len(groups),size=(5000,len(groups)))
    sample = groups[draws].sum(axis=1)
    return np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist()


def summarize(rows,arms):
    core = {arm:metric(rows,arm) for arm in ('native',*arms)}
    for arm in ('joint','joint_donor','joint_global_guard','frnet_priority','joint_portable'):
        core[arm]['scaffold_ci95'] = bootstrap(rows,arm,'native')
    contrasts = {arm:metric(rows,'joint',arm) for arm in ('frnet','exp49','joint_donor')}
    for arm in contrasts:
        contrasts[arm]['scaffold_ci95'] = bootstrap(rows,'joint',arm)
    classes = Counter(r['interaction'] for r in rows)
    return dict(arms=core, contrasts=contrasts, interaction=classes,
                gained_top1_over_both=[r['name'] for r in rows if r['ranks']['joint']==1 and r['ranks']['frnet']!=1 and r['ranks']['exp49']!=1],
                preservation_vs_both=[r['name'] for r in rows if rr(r['ranks']['joint'])>max(rr(r['ranks']['frnet']),rr(r['ranks']['exp49']))],
                conflicts=[r['name'] for r in rows if r['interaction']=='conflict'])


def crosscheck(panel, rows):
    if panel=='mfsa':
        source = read(ROOT/'exp49/mfsa/results.json')['observed_25']
        if int(source['changed_lists'])!=sum(r['heads']['exp49']!=r['heads']['native'] for r in rows):
            raise ValueError('MFSA portable arm differs from the published change count')
        return
    file = ROOT/'exp49/head_changes.csv'
    frame = pd.read_csv(file,dtype={'limit':int})
    for variant,arm in (('all','exp49'),('portable','portable')):
        choices = frame.loc[frame.panel.eq(panel)&frame.limit.eq(25)&frame.arm.eq(variant)].set_index('mid').new_leader.to_dict()
        reproduced = {r['mid']:r['heads'][arm] for r in rows if r['heads'][arm]!=r['heads']['native']}
        if choices != reproduced:
            raise ValueError(f'Frozen Exp49 rank-25 {variant} winners differ for {panel}')
    official = read(ROOT/f'exp23/{panel}_official.json')['policies']['ice_tail']
    if abs(mean(rr(r['ranks']['native']) for r in rows)-official['mrr'])>1e-12:
        raise ValueError(f'Official native MRR differs for {panel}')
    ref = pd.read_csv(ROOT/'exp53/pairs.csv')
    for src,arm in (('actual','frnet'),('donor','donor_frnet')):
        actual = ref.loc[ref.panel.eq(panel)&ref.arm.eq(src)&ref.protection.eq('guarded')].set_index('mid').final_rank
        if any(r['ranks'][arm]!=actual.at[r['mid']] for r in rows):
            raise ValueError(f'Published Exp53 arm differs for {panel}/{src}')


def main():
    path = HERE/'blind.json'
    stamp = read(HERE/'freeze.json')
    if digest(path)!=stamp['output'] or digest(HERE/'PROTOCOL.md')!=stamp['protocol']:
        raise ValueError('Blind combinations changed after sealing')
    blind = read(path)
    reports = {}
    rows_all = []
    label_seals = {}
    for panel, folder in PANELS.items():
        label_path = folder/'labels.json'
        label_seals[panel] = digest(label_path)
        labels = {r['molecule_id']:r for r in read(label_path)}
        if set(blind[panel])!=set(labels):
            raise ValueError(f'Labels and lists differ for {panel}')
        arms = ARMS+('portable_donor',) if panel=='mfsa' else ARMS
        rows = []
        for mid, d in blind[panel].items():
            source = labels[mid]
            true = source['truth_metric_key']
            old = d['native']
            choices = {arm:promote(old,d[arm]) for arm in arms}
            if any(sorted(s)!=sorted(old) for s in choices.values()):
                raise ValueError('A head policy changed the universe')
            a,b = d['frnet'],d['exp49']
            interaction = ('agree' if a==b else 'conflict') if a and b else ('frnet_only' if a else ('exp49_only' if b else 'neither'))
            cand = dict(panel=panel,mid=mid,name=source['name'],interaction=interaction,protected=d['protected'],
                        scaffold=family(source['smiles']),
                        ranks=dict(native=rank(old,true),**{arm:rank(choice,true) for arm,choice in choices.items()}),
                        heads=dict(native=old[0] if old else None,**{arm:s[0] if s else None for arm,s in choices.items()}))
            rows.append(cand)
        crosscheck(panel,rows)
        result = summarize(rows,arms)
        families = {name:[r for r in rows if r['scaffold']==name] for name in sorted({r['scaffold'] for r in rows})}
        result['families'] = {name:{arm:dict(n=len(group),mrr=metric(group,arm)['mrr'],delta_mrr=metric(group,arm)['delta_mrr'])
                                    for arm in ('native','frnet','exp49','joint','joint_donor','joint_global_guard','joint_portable')}
                              for name,group in families.items()}
        if panel=='rypar':
            exclude = {r['molecule_id'] for r in read(folder/'label_qc.json')['exclude_from_sensitivity']}
            result['label_qc_sensitivity'] = summarize([r for r in rows if r['mid'] not in exclude],arms)
        reports[panel] = result
        rows_all.extend(rows)
        print(panel,result['interaction'],[(arm,r['delta_mrr'],r['gains_top1'],r['losses_top1'])
                                           for arm,r in result['arms'].items() if arm in ('frnet','exp49','joint','joint_donor','joint_global_guard')],flush=True)
    primary = [r for r in rows_all if r['panel']!='mfsa']
    combined = summarize(primary,ARMS)
    freeze(HERE/'results.json',dict(total_primary=combined,panels=reports,labels=label_seals,rows=rows_all,
                                   blind_sha=digest(HERE/'freeze.json')))


if __name__=='__main__':
    main()
