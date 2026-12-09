"""Score the blinded replays, retaining every list position and the preregistered arms."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import pandas as pd

from evaluate_rescues import evaluate, key, rank, read_candidates, read_frame, summarize


HERE = Path(__file__).resolve().parent
NOVEL = HERE.parent / 'exp01/results/novel'


def score(frame, labels, variants, out, exclusions):
    for variant, (path, arms) in variants.items():
        if path.suffix=='.parquet':
            preds = pd.read_parquet(path)
        else:
            preds = read_candidates(path)
        paired = evaluate(labels,frame,preds,arms)
        folder = out / variant
        folder.mkdir(parents=True,exist_ok=True)
        paired.to_csv(folder/'paired_ranks.csv',index=False)
        for ignored, suffix in ((set(),''),(exclusions,'_sensitivity')):
            if suffix and not ignored:
                continue
            data = paired[~paired.molecule_id.isin(ignored)]
            metrics = {arm:{policy:summarize(rows) for policy,rows in part.groupby('rule')}
                       for arm,part in data.groupby('arm')}
            (folder/f'metrics{suffix}.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')


def original_agreement(frame,labels,path,out,exclusions):
    # The original Exp01 rule promotes an agreement even when the base already contains it.
    pred = pd.read_parquet(path)
    tops = pred[pred.arm.eq('agreement')].set_index('molecule_id').smiles
    if tops.index.duplicated().any():
        raise ValueError('Only one agreement winner is allowed per query')
    truths = labels.set_index('molecule_id').truth_metric_key
    rows = []
    for mid,smiles in frame.itertuples(index=False):
        original = [key(s.strip()) for s in smiles.split(';') if s.strip()]
        winner = key(tops[mid]) if mid in tops else None
        final = ([winner,*[k for k in original if k!=winner]][:25] if winner else original)
        rows.append(dict(molecule_id=mid,truth_metric_key=truths[mid],original_rank=rank(original,truths[mid]),
                         final_rank=rank(final,truths[mid]),insertions=int(final!=original),promoted=winner))
    paired = pd.DataFrame(rows)
    folder = out/'simulators'
    paired.to_csv(folder/'agreement_to_first_ranks.csv',index=False)
    for ignored,suffix in ((set(),''),(exclusions,'_sensitivity')):
        if suffix and not ignored:
            continue
        d = paired[~paired.molecule_id.isin(ignored)]
        m = summarize(d)
        m.update(top1_gained=int((d.original_rank.ne(1)&d.final_rank.eq(1)).sum()),
                 top1_lost=int((d.original_rank.eq(1)&d.final_rank.ne(1)).sum()))
        (folder/f'agreement_to_first{suffix}.json').write_text(json.dumps(m,indent=2),encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=('rypar','ciead','myco'))
    p.add_argument('--wait',action='store_true',help='Follow the private Kaggle download and score as soon as the audited files are complete.')
    args = p.parse_args()
    name = args.panel
    rypar = name=='rypar'
    myco = name=='myco'
    external = HERE.parent/'exp07'
    panel = external/'myco_panel' if myco else HERE / ('panel' if rypar else 'panel/ciead')
    inputs = external/'base531/results' if myco else HERE / ('base531/results' if rypar else 'base531/ciead/results')
    out = external/'results/myco_0531' if myco else HERE/'results'/f'{name}_0531'
    labels = read_frame(panel/'labels.json')
    csv = inputs/'replay_ranked.csv'
    audit_file = inputs/'replay_audit.json'
    if args.wait:
        print(f'Waiting for the final audited {name} ranking',flush=True)
        end = time.monotonic()+9*3600
        while time.monotonic()<end:
            if csv.is_file() and audit_file.is_file():
                try:
                    recorded = json.loads(audit_file.read_bytes())['final_sha']
                except (ValueError, KeyError):
                    recorded = None
                if recorded==hashlib.sha256(csv.read_bytes()).hexdigest():
                    break
            time.sleep(10)
    audit = json.loads(audit_file.read_bytes())
    manifest = json.loads((panel/'blind/blind_manifest.json').read_bytes())
    if not (audit['query_sha']==manifest['sha256'] and audit['final_sha']==hashlib.sha256(csv.read_bytes()).hexdigest()
            and audit['molecules']==manifest['molecules'] and audit['spectra']==manifest['spectra']
            and audit['rerun'] and not audit['competition_submission']):
        raise ValueError('Panel, replay and output checksums must agree')
    base = read_frame(csv)
    exclusion = {r['molecule_id'] for r in json.loads((HERE/'panel/label_qc.json').read_bytes())['exclude_from_sensitivity']} if rypar else set()
    v = external/'conjugates' if myco else HERE/'runs_extended'
    variants = {
        'original':(HERE/'runs/independent/predictions.jsonl' if rypar else v/'original'/name/'predictions.jsonl',['dual','shuffled_b']),
        'extended':(v/'extended'/('primary_retrospective' if rypar else name)/'predictions.jsonl',['dual','shuffled_b']),
        'simulators':(NOVEL/f'{name}_all_proposals.parquet',['agreement','lotus_margin','ice_margin','both_top5'])}
    score(base,labels,variants,out,exclusion)
    original_agreement(base,labels,variants['simulators'][0],out,exclusion)
    target = labels.set_index('molecule_id')
    pre = read_frame(inputs/'replay_before_rank1.csv').set_index('molecule_id') if (inputs/'replay_before_rank1.csv').exists() else None
    engine_path = inputs/'engine1_initial_verified.json'
    e1 = json.loads(engine_path.read_bytes()) if engine_path.exists() else None
    cas = []
    for mid,ss in base.itertuples(index=False):
        truth = target.loc[mid,'truth_metric_key']
        rr = lambda value: rank([key(s.strip()) for s in value if s.strip()],truth)
        cas.append(dict(molecule_id=mid,name=target.loc[mid,'name'],truth_metric_key=truth,
                        final_rank=rr(ss.split(';')),
                        before_last_swap=rr(pre.loc[mid,'smiles'].split(';')) if pre is not None else None,
                        verified_initial_engine1_rank=rr(e1[mid]['smiles']) if e1 is not None and mid in e1 else None,
                        reviewed_label=int(mid not in exclusion)))
    case = pd.DataFrame(cas).merge(pd.read_csv(NOVEL/f'{name}_window_truth.csv'),on=['molecule_id','truth_metric_key'])
    case.to_csv(out/'base_and_simulator_ranks.csv',index=False)
    summary = dict(panel=name,identities=len(case),placeholders=audit.get('empty_or_placeholder'),
                   misses=int(case.final_rank.eq(0).sum()),top1=int(case.final_rank.eq(1).sum()),
                   final_sha=audit['final_sha'],simulator_overlap={})
    for ident,rows in [('all',case),('missed_by_base',case[case.final_rank.eq(0)])]:
        summary['simulator_overlap'][ident] = {s:{'in_window':int(rows[s+'_rank'].notna().sum()),
             'top25':int((rows[s+'_rank'].between(1,25) & rows[s+'_score'].gt(0)).sum()),
             'top1':int((rows[s+'_rank'].eq(1) & rows[s+'_score'].gt(0)).sum())} for s in ('lotus','ice')}
    (out/'base_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
