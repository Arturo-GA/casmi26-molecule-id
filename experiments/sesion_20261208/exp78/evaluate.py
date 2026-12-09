"""Check completeness, seal blind predictions, and evaluate both Exp78 arms."""

from collections import defaultdict
from math import isfinite

from run import EXPECTED_WEIGHTS, HERE, INPUTS, digest
from prepare import PANELS, ROOT, read
from score import write_json

EPS=1e-7


def decision(entry, predictions, mode):
    baseline=entry['baseline']
    tail=baseline[-1]
    off=sorted(((predictions[k][mode]['cos_sim_0.01'],k) for k in predictions if k not in baseline),reverse=True)
    strict=bool(off and (len(off)==1 or off[0][0]-off[1][0]>EPS))
    wins_tail=(strict and set(predictions)==set(entry['candidates']) and tail in predictions
               and off[0][0]-predictions[tail][mode]['cos_sim_0.01']>EPS)
    ranking=baseline[:-1]+[off[0][1]] if wins_tail else baseline
    return dict(outside=off,ranked=ranking,strict_winner=off[0][1] if strict else None,changed=wins_tail)


def rank25(ranking,key):
    return ranking.index(key)+1 if key in ranking else None


def reciprocal(rank):
    return 1/rank if rank else 0.0


def summarize(rows):
    n=len(rows)
    out={'queries':n,'baseline_mrr':sum(reciprocal(r['base_rank']) for r in rows)/n,
         'truth_in_scored_omissions':sum(r['scored_truth_omission'] for r in rows),
         'truth_in_frozen_omissions':sum(r['frozen_truth_omission'] for r in rows),
         'candidate_failures':sum(r['n_failures'] for r in rows)}
    for arm in ('real','donor'):
        out[arm]=dict(
            changed=sum(r[arm]['changed'] for r in rows),
            rescued=sum(r[arm]['rank'] is not None and r['base_rank'] is None for r in rows),
            lost=sum(r[arm]['rank'] is None and r['base_rank'] is not None for r in rows),
            delta_mrr=sum(reciprocal(r[arm]['rank'])-reciprocal(r['base_rank']) for r in rows)/n,
            omission_top1=sum(r[arm]['omission_top1'] for r in rows),
            omission_mrr=sum(reciprocal(r[arm]['omission_rank']) for r in rows)/n)
    return out


def main():
    entries=read(INPUTS)['queries']
    source=HERE/'runs'
    wanted=[source/f"{q['molecule_id']}.json" for q in entries]
    missing=sum(not path.is_file() for path in wanted)
    if missing:
        print(f'Exp78 partial: {len(entries)-missing}/{len(entries)} queries. Results will be evaluated after resume.')
        return
    hashes={}
    viable={}
    qc=defaultdict(int)
    for entry,path in zip(entries,wanted,strict=True):
        record=read(path)
        hashes[path.name]=digest(path)
        assert record['inputs_sha256']==digest(INPUTS)
        assert record['weights_sha256']==EXPECTED_WEIGHTS
        assert record['score_sha256']==digest(HERE/'score.py')
        assert record['molecule_id']==entry['molecule_id'] and record['panel']==entry['panel'] and record['adduct']==entry['adduct']
        predictions=record['scores']
        assert set(predictions) | {k for k,_,_ in record['failures']}==set(entry['candidates'])
        for scores in predictions.values():
            a,b=(scores[arm]['cos_sim_0.01'] for arm in ('real','donor'))
            assert all(isfinite(v) and 0<=v<=1+EPS for v in (a,b))
            qc['paired_candidate_scores']+=1
            qc['different_real_donor']+=abs(a-b)>EPS
            qc['real_nonzero']+=a>EPS
            qc['donor_nonzero']+=b>EPS
        viable[entry['molecule_id']]={arm:decision(entry,predictions,arm) for arm in ('real','donor')}
        viable[entry['molecule_id']]['n_failures']=len(record['failures'])
    write_json(HERE/'prediction_freeze.json',dict(prediction_files=hashes,inputs_sha256=digest(INPUTS),
                                                protocol_sha256=digest(HERE/'PROTOCOL.md'),qc=qc))

    labels={}
    for panel,(directory,*_) in PANELS.items():
        path=ROOT/directory/'labels.json'
        labels[panel]={r['molecule_id']:r['truth_metric_key'] for r in read(path)}
    rows=[]
    for entry in entries:
        mid,panel=entry['molecule_id'],entry['panel']
        state=viable[mid]
        label=labels[panel][mid]
        scored=dict((key,value) for value,key in state['real']['outside'])
        row=dict(molecule_id=mid,panel=panel,adduct=entry['adduct'],base_rank=rank25(entry['baseline'],label),
                 scored_truth_omission=label in scored,frozen_truth_omission=label in entry['candidates'] and label not in entry['baseline'],
                 n_failures=state['n_failures'])
        for arm in ('real','donor'):
            result=state[arm]
            score_by_key={key:score for score,key in result['outside']}
            rank=(sum(v>=score_by_key[label]-EPS for v in score_by_key.values()) if label in score_by_key else None)
            row[arm]=dict(rank=rank25(result['ranked'],label),changed=result['changed'],omission_rank=rank,
                          omission_top1=result['strict_winner']==label)
        rows.append(row)
    groups={'all':rows}
    for group in PANELS:
        groups[group]=[r for r in rows if r['panel']==group]
    for mode in {r['adduct'] for r in rows}:
        groups[mode]=[r for r in rows if r['adduct']==mode]
    report=dict(qc=qc,groups={k:summarize(v) for k,v in groups.items() if v},rows=rows,
                predictions_sha256=digest(HERE/'prediction_freeze.json'))
    write_json(HERE/'results.json',report)
    print(report['groups']['all'])


if __name__=='__main__':
    main()
