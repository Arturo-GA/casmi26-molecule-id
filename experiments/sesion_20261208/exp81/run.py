"""Join sealed Exp74 lists to sealed RRC2 ranks before evaluating any labels."""

from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp64'))
from compare_layers import PANELS, digest, read, seal

EXP74 = ROOT/'exp74'
EXP79 = ROOT/'exp79'
PROTOCOL_SHA = 'cb5a30b718a55459f5380a316a851f85e5311a33f0148042b3965809d201c945'


def swap(values,ranks):
    options = []
    for idx in range(1,min(4,len(values)-1)):
        first,second = values[idx:idx+2]
        if first not in ranks or second not in ranks:
            continue
        gap = ranks[first]-ranks[second]
        if gap>=5 and ranks[second]<=5:
            options.append((gap,-idx,first,second))
    next_order = values.copy()
    if not options:
        return next_order,None
    gap,reverse_idx,first,second = max(options)
    idx = -reverse_idx
    next_order[idx:idx+2] = second,first
    return next_order,dict(position=idx+1,down=first,up=second,rrc_rank_gap=gap)


def blend(row,mode):
    prediction = row['arms'][mode]
    order = prediction['choices']['blend_0.75']
    scores = prediction['scores'][1][:len(row['base'])]
    if (len(order)!=len(row['base']) or order[:1]!=row['base'][:1] or set(order)!=set(row['base'])):
        raise ValueError('Exp74 published blend left its native universe or changed its first candidate')
    complete = len(scores)==len(row['base']) and all(v is not None and math.isfinite(v) for v in scores)
    return order,complete


def paired_donor(row,group,by_id,schedule,runtime):
    exact_views = row['donor_views']==runtime['views']==len(group)
    recorded = by_id.get(row['donor'],[])
    left,right = [],[]
    for i,target in enumerate(group):
        adduct = [donor for donor in recorded if donor.adduct==target.adduct]
        left.append(adduct[i%len(adduct)].spectrum_id if adduct else None)
        right.append(schedule.get(target.spectrum_id))
    same = exact_views and all(left) and left==right
    return dict(exp74_donor=row['donor'],exp74_view_count=row['donor_views'],exp79_view_count=runtime['views'],
                exp74_spectra=left,exp79_spectra=right,exact_spectrum_pair=bool(same))


def freeze():
    protocol = HERE/'PROTOCOL.md'
    if digest(protocol)!=PROTOCOL_SHA:
        raise ValueError('The pre-specified Exp81 protocol changed')
    sources = {}

    def pin(path,expected=None):
        value = digest(path)
        if expected is not None and value!=expected:
            raise ValueError(f'Unexpected sealed input {path}')
        sources[path.relative_to(ROOT).as_posix()] = value
        return path

    rrc = read(pin(EXP79/'prediction_freeze.json'))
    history = read(pin(EXP79/'schedule.json',rrc['inputs']['schedule']))
    exp74 = read(pin(EXP74/'freeze.json'))
    blind = {}
    coverage = {}
    for panel in (*PANELS,'mfsa'):
        original = read(pin(EXP74/f'{panel}_blind.json',exp74.get(panel)))
        control = history['cases'][panel]
        originals = original['rows']
        if set(originals)!=set(control):
            raise ValueError(f'Query inventories disagree in {panel}')
        parity = sum(r['base']==control[mid]['base'] for mid,r in originals.items())
        coverage[panel] = dict(n=len(control),exact_order=parity,
                               same_head=sum(r['base'][:1]==control[mid]['base'][:1] for mid,r in originals.items()))
        if parity!=len(control):
            continue
        template = ROOT/PANELS[panel][0]/'blind/casmi_blind_panel.parquet'
        path = pin(template,original['hashes']['spectra'])
        if digest(path)!=history['sources'][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f'Donor spectrum source differs in {panel}')
        acquisition = pd.read_parquet(path,columns=['molecule_id','adduct','spectrum_id'])
        by_id = {mid:list(block.itertuples(index=False)) for mid,block in acquisition.groupby('molecule_id',sort=False)}
        blind[panel] = {}
        for mid,r in originals.items():
            filename = f'{panel}_{mid}.json'
            rec = read(pin(EXP79/'per_query'/filename,rrc['predictions'][filename]))
            if rec['input']!=rrc['inputs'] or rec['panel']!=panel or rec['molecule_id']!=mid:
                raise ValueError('RRC2 query receipt belongs to another run')
            pred = rec['results']
            before = r['base']
            case = dict(base=before,donor_provenance=paired_donor(r,by_id[mid],by_id,history['donors'][panel],pred))
            for mode,tags in (('actual','real'),('donor','donor')):
                ordered,fr_valid = blend(r,tags)
                ranks = pred[mode]['ranks']
                valid = fr_valid and pred[mode]['state']=='complete' and all(k in ranks for k in before)
                if mode=='donor':
                    valid = valid and r['donor_views']>0 and pred['views']>0
                side = ordered if valid else before
                independent,solo = swap(before,ranks) if valid else (before,None)
                combined,after = swap(side,ranks) if valid else (before,None)
                if combined[5:]!=side[5:] or combined[:1]!=before[:1] or set(combined)!=set(before):
                    raise ValueError('Exp81 mutated protected positions or candidate membership')
                case[mode] = dict(eligible=bool(valid),exp74=side,rrc2=independent,combined=combined,
                                  swap_solo=solo,swap_combined=after)
            blind[panel][mid] = case
    seal(HERE/'blind.json',dict(coverage=coverage,panels=blind))
    seal(HERE/'freeze.json',dict(protocol=PROTOCOL_SHA,code=digest(Path(__file__)),sources=sources,
                               blind=digest(HERE/'blind.json')))
    print('Blind alignment',coverage,flush=True)


def position(values,truth):
    return values.index(truth)+1 if truth in values else 0


def measures(rows,arm,reference):
    a = rows[arm]
    b = rows[reference]
    rr = lambda col: 1/col.where(col.gt(0),np.inf)
    diff = rr(a)-rr(b)
    clusters = pd.DataFrame({'delta':diff,'identity':rows.identity}).groupby('identity').delta
    sums,counts = clusters.sum().to_numpy(),clusters.size().to_numpy()
    draws = np.random.default_rng(81).integers(len(sums),size=(5000,len(sums)))
    estimate = sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    return dict(n=len(a),molecules=len(sums),mrr=float(rr(a).mean()),delta_mrr=float(diff.mean()),
                ci95=np.quantile(estimate,[.025,.975]).tolist(),wins=int(diff.gt(0).sum()),losses=int(diff.lt(0).sum()),
                top1=int(a.eq(1).sum()),first_gained=int((a.eq(1)&b.ne(1)).sum()),first_lost=int((a.ne(1)&b.eq(1)).sum()),
                top25=int(a.gt(0).sum()))


def summary(rows):
    if rows.empty:
        return None
    base = ['real_exp74','real_rrc2','real_combined']
    donor = ['donor_exp74','donor_rrc2','donor_combined']
    valid = rows[rows.real_eligible]
    paired = valid[valid.donor_eligible]
    exact = paired[paired.exact_donor]
    arms = {name:measures(valid,name,'base') for name in base} if len(valid) else {}
    if len(valid):
        arms['combined_vs_exp74'] = measures(valid,'real_combined','real_exp74')
        arms['combined_vs_rrc2'] = measures(valid,'real_combined','real_rrc2')
    for frame,name in ((paired,'paired'),(exact,'identical_donor_spectra')):
        if not len(frame):
            continue
        arms[name] = {arm:measures(frame,arm,'base') for arm in [*base,*donor]}
        arms[name].update(real_combined_vs_exp74=measures(frame,'real_combined','real_exp74'),
                          donor_combined_vs_exp74=measures(frame,'donor_combined','donor_exp74'),
                          real_vs_donor_combined=measures(frame,'real_combined','donor_combined'))
    return dict(total=len(rows),real_eligible=len(valid),paired_donor=len(paired),same_donor_views=len(exact),
                combined_changed_vs_exp74=int(valid.real_joint_swap.sum()),
                rrc2_only_changed_vs_base=int(valid.real_solo_swap.sum()),arms=arms)


def evaluate():
    path = HERE/'blind.json'
    receipt = read(HERE/'freeze.json')
    if (digest(path)!=receipt['blind'] or digest(HERE/'PROTOCOL.md')!=receipt['protocol']
            or digest(Path(__file__))!=receipt['code'] or any(digest(ROOT/n)!=h for n,h in receipt['sources'].items())):
        raise ValueError('The blind Exp81 evidence changed before evaluation')
    blind = read(path)
    collected, label_hashes = [],{}
    for panel,data in blind['panels'].items():
        label_path = ROOT/PANELS[panel][0]/'labels.json'
        labels = {r['molecule_id']:r for r in read(label_path)}
        label_hashes[panel] = digest(label_path)
        if set(labels)!=set(data):
            raise ValueError(f'Label inventory differs in {panel}')
        for mid,pred in data.items():
            label = labels[mid]
            truth = label['truth_metric_key']
            case = dict(panel=panel,mid=mid,name=label['name'],identity=truth,base=position(pred['base'],truth),
                        exact_donor=pred['donor_provenance']['exact_spectrum_pair'])
            for mode,origin in (('real','actual'),('donor','donor')):
                r = pred[origin]
                case.update({f'{mode}_{name}':position(r[name],truth) for name in ('exp74','rrc2','combined')})
                case.update({f'{mode}_eligible':r['eligible'],f'{mode}_joint_swap':r['swap_combined'] is not None,
                             f'{mode}_solo_swap':r['swap_solo'] is not None})
            collected.append(case)
    frame = pd.DataFrame(collected)
    frame.to_csv(HERE/'paired.csv',index=False)
    pool = {'replays_294':summary(frame),**{panel:summary(rows) for panel,rows in frame.groupby('panel')}}
    seal(HERE/'results.json',dict(coverage=blind['coverage'],panels=pool,labels=label_hashes,
                                  freeze=digest(HERE/'freeze.json'),paired=digest(HERE/'paired.csv')))
    for panel,row in pool.items():
        print(panel,row['real_eligible'],row['paired_donor'],row['same_donor_views'],
              {k:round(v['delta_mrr'],6) for k,v in row['arms'].items() if 'delta_mrr' in v},flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        freeze()
        evaluate()
    else:
        {'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
