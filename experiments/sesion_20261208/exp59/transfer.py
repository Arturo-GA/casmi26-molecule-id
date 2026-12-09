"""Show any open-world value of the frozen isomer ranker on complete Exp19 windows."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from threadpoolctl import threadpool_limits

from cohort import HERE, ROOT, digest, freeze, read
from fragment_features import NAMES, group_features, observation
from heldout import EXP19


OUT = HERE/'external'
sys.path.insert(0,str(ROOT/'exp23'))
from compare import PANELS, apply, key, rank, summarize
from prepare import blind_queries, metadata_catalogue
from score_blind import leaders
from sim_core import consensus


def plan():
    OUT.mkdir(exist_ok=True)
    outputs = EXP19/'run/blind'
    receipt = read(outputs/'prediction_freeze.json')
    packed = EXP19/'catalogue_cache/bank_validation'
    bank = read(packed/'bank.json')
    compatibility = read(packed/'rank_parity.json')
    expected_list = read(packed/'submission_parity.json')
    if compatibility['bank_sha256']!=digest(packed/'bank.json') or expected_list['bank']!=digest(packed/'bank.json'):
        raise ValueError('Existing exact bank parity receipt references another bank')
    if any(digest(packed/f)!=h for f,h in bank['sha256'].items()):
        raise ValueError('Original validation bank changed')
    selection = EXP19/'run/selection.json'
    if digest(selection)!=read(EXP19/'run/inference_freeze.json')['selection_sha256']:
        raise ValueError('Original validation windows changed')
    sources = {str(p.relative_to(ROOT)):digest(p) for p in (outputs/'prediction_freeze.json', packed/'bank.json',
                                                            packed/'rank_parity.json',packed/'submission_parity.json',
                                                            selection,HERE/'TRANSFER.md',Path(__file__),HERE/'model.json')}
    for panel, (source,replay) in PANELS.items():
        q = ROOT/source/'blind/casmi_blind_panel.parquet'
        baseline = ROOT/replay/'replay_ranked.csv'
        parity = EXP19/'competition_candidate/parity'/f'{panel}_head_tail.csv'
        normalization = ROOT/replay/'frozen_candidate_evidence.parquet'
        audit = read(ROOT/replay/'replay_audit.json')
        expected = read(ROOT/f'exp23/{panel}_official.json')['policies']['ice_tail']['lists_sha256']
        if digest(q)!=audit['query_sha'] or digest(baseline)!=audit['final_sha'] or digest(parity)!=expected or expected_list['panels'][panel]['output_sha256']!=expected:
            raise ValueError(f'External frozen replay or native reference differs in {panel}')
        for name in ('fresh_ranked.parquet','isdb_ranked.parquet','query_decisions.json'):
            p = outputs/panel/name
            if digest(p)!=receipt['panels'][panel]['files'][name]:
                raise ValueError(f'Frozen simulator evidence changed for {panel}')
            sources[p.relative_to(ROOT).as_posix()] = digest(p)
        if digest(outputs/panel/'fresh_ranked.parquet')!=compatibility['panels'][panel]['original_sha256']:
            raise ValueError('Existing bank parity does not validate this exact ranking')
        sources.update({p.relative_to(ROOT).as_posix():digest(p) for p in (q,baseline,parity,normalization)})
    freeze(OUT/'plan.json',dict(inputs=sources,scope=list(PANELS)))
    print('External inputs pinned for',len(PANELS),'panels',flush=True)


def base_lists(path,known):
    return {mid:[known[s] if s in known else key(s) for s in seq.split(';') if s] for mid,seq in
            pd.read_csv(path,keep_default_na=False,dtype=str).itertuples(index=False)}


def lists(base, forward, isdb):
    left,right = leaders(forward),leaders(isdb)
    heads = {mid:left[mid]['metric_key'] for mid in left.keys()&right.keys() if left[mid]['metric_key']==right[mid]['metric_key']}
    tails = consensus(isdb,forward)
    tails['key'] = tails.smiles.map(key)
    groups = {mid:[g.key.tolist() for _,g in block.groupby('rank',sort=True)] for mid,block in tails.groupby('molecule_id')}
    return {mid:apply(row,dict(ice=heads.get(mid),tail=groups.get(mid,[])),'ice_tail') for mid,row in base.items()}


@lru_cache(maxsize=None)
def formula_of(smiles):
    structure = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(structure) if structure is not None else None


def rerank_scores(forward, observed, offset, mz, weight, row_by_smiles, model):
    arms = {name:forward.copy() for name in ('adapted','shuffled')}
    touched = Counter()
    for mid, frame in forward.groupby('molecule_id'):
        groups = defaultdict(list)
        for item in frame.itertuples():
            formula = formula_of(item.smiles)
            if formula:
                groups[formula].append(item)
        if not observed[mid]:
            raise ValueError('Expected every complete query to have H+ views')
        for candidates in groups.values():
            if len(candidates)<2:
                continue
            touched[mid] += 1
            native = sorted(candidates,key=lambda item:(-item.score,item.smiles))
            sims = []
            for item in native:
                i = row_by_smiles[item.smiles]
                a,b = offset[i:i+2]
                sims.append((mz[a:b],weight[a:b]))
            x = group_features([dict(smiles=v.smiles) for v in native],sims,observed[mid])
            for mode, frame_out in arms.items():
                utilities = x@np.asarray(model[mode])
                order = np.argsort(-np.round(utilities,12),kind='stable')
                frame_out.loc[[native[i].Index for i in order],'score'] = [c.score for c in native]
    for frame in arms.values():
        frame['rank_low'] = frame.groupby('molecule_id').score.rank(method='min',ascending=False).astype(int)
        frame['rank_high'] = frame.groupby('molecule_id').score.rank(method='max',ascending=False).astype(int)
    return arms,touched


def head_keys(frame):
    return {mid:row['metric_key'] for mid,row in leaders(frame).items()}


def predict():
    stamp = read(OUT/'plan.json')
    if any(digest(ROOT/p)!=h for p,h in stamp['inputs'].items()):
        raise ValueError('Frozen transfer inputs changed')
    model = read(HERE/'model.json')
    gate = read(HERE/'heldout_results.json')
    if not gate['eligible_for_transfer'] or gate['model']!=digest(HERE/'model.json') or model['features']!=NAMES:
        raise ValueError('Independent discrimination gate did not open')
    bank = EXP19/'catalogue_cache/bank_validation'
    offset = np.load(bank/'offset.npy',mmap_mode='r')
    mz = np.load(bank/'mz_centi.npy',mmap_mode='r').astype(np.float64)/100
    weight = np.load(bank/'weights.npy',mmap_mode='r')
    meta = metadata_catalogue()
    rows = {s:i for i,s in enumerate(meta.smiles)}
    plan = read(EXP19/'run/selection.json')
    references = {panel:pd.read_parquet(EXP19/'run/blind'/panel/'fresh_ranked.parquet') for panel in PANELS}
    library = pd.concat([pd.read_parquet(ROOT/replay/'frozen_candidate_evidence.parquet',columns=['smiles','metric_key'])
                         for _,replay in PANELS.values()])
    known = pd.concat([library,*[r[["smiles","metric_key"]] for r in references.values()]]).dropna().drop_duplicates()
    if not known.smiles.is_unique:
        raise ValueError('Frozen external ranks contain inconsistent identities for one SMILES')
    keys = dict(zip(known.smiles,known.metric_key,strict=True))
    output = {}
    parity = read(bank/'rank_parity.json')
    possible = np.diff(offset)>0
    for panel,(source,replay) in PANELS.items():
        queries,_ = blind_queries(panel)
        q = pd.read_parquet(ROOT/source/'blind/casmi_blind_panel.parquet').query('adduct == "[M+H]+"')
        observed = defaultdict(list)
        for row in q.itertuples():
            obs = observation(row)
            if obs is not None:
                observed[row.molecule_id].append(obs)
        full_rows = [mid for mid,selected in plan[panel].items() if selected]
        complete = {mid:queries[mid] for mid in full_rows if np.all(possible[plan[panel][mid]])}
        work = EXP19/'run/blind'/panel
        native = references[panel].reset_index(drop=True)
        if set(native.molecule_id)!=set(complete) or len(native)!=parity['panels'][panel]['identities']:
            raise ValueError('Expected complete frozen native forward rankings')
        isdb = pd.read_parquet(work/'isdb_ranked.parquet')
        base = base_lists(ROOT/replay/'replay_ranked.csv',keys)
        before = lists(base,native,isdb)
        if before!=base_lists(EXP19/'competition_candidate/parity'/f'{panel}_head_tail.csv',keys):
            raise ValueError('Official head + tail comparator differs')
        variants,touched = rerank_scores(native,observed,offset,mz,weight,rows,model)
        ranks = {'native':native,**variants}
        heads = {mode:head_keys(df) for mode,df in dict(isdb=isdb,**ranks).items()}
        output[panel] = dict(native=before,adapted=lists(base,variants['adapted'],isdb),
                             shuffled=lists(base,variants['shuffled'],isdb), complete=len(complete),
                             incomplete=len(full_rows)-len(complete), with_same_formula_rivals=len(touched),
                             formula_groups=sum(touched.values()),forward_and_isdb_leaders=heads)
        pd.concat([v.assign(arm=mode) for mode,v in ranks.items()],ignore_index=True).to_parquet(OUT/f'{panel}_forward.parquet',index=False)
    path = OUT/'blind_lists.json'
    freeze(path,output)
    freeze(OUT/'blind_freeze.json',dict(lists=digest(path),plan=digest(OUT/'plan.json'),gate=digest(HERE/'heldout_results.json'),
                                      ranked={panel:digest(OUT/f'{panel}_forward.parquet') for panel in PANELS}))


def evaluate():
    path = OUT/'blind_lists.json'
    receipt = read(OUT/'blind_freeze.json')
    if digest(path)!=receipt['lists'] or digest(HERE/'heldout_results.json')!=receipt['gate']:
        raise ValueError('Frozen external transfers have changed')
    frozen = read(path)
    results = {}
    for panel,(source,_) in PANELS.items():
        src = OUT/f'{panel}_forward.parquet'
        if digest(src)!=receipt['ranked'][panel]:
            raise ValueError('Forward ranks changed')
        rankdata = pd.read_parquet(src).set_index(['arm','molecule_id','metric_key'])
        labels = {r['molecule_id']:r for r in read(ROOT/source/'labels.json')}
        panel_data = frozen[panel]
        total = {}
        for arm in ('native','adapted','shuffled'):
            list_out = panel_data[arm]
            rows = []
            audit = Counter()
            leaders_by_model = panel_data['forward_and_isdb_leaders']
            for mid,label in labels.items():
                k = label['truth_metric_key']
                old,new = rank(panel_data['native'][mid],k),rank(list_out[mid],k)
                idx = (arm,mid,k)
                f = int(rankdata.at[idx,'rank_high']) if idx in rankdata.index else None
                prior_head = leaders_by_model['native'].get(mid)
                new_head = leaders_by_model[arm].get(mid)
                isdb_head = leaders_by_model['isdb'].get(mid)
                native_agree = bool(prior_head and prior_head==isdb_head)
                adapted_agree = bool(new_head and new_head==isdb_head)
                head_changed = list_out[mid][:1]!=panel_data['native'][mid][:1]
                audit['forward_leader_changed'] += prior_head!=new_head
                audit['forward_leader_truth_gained'] += prior_head!=k and new_head==k
                audit['forward_leader_truth_lost'] += prior_head==k and new_head!=k
                audit['consensus_with_isdb_gained'] += not native_agree and adapted_agree
                audit['consensus_with_isdb_lost'] += native_agree and not adapted_agree
                audit['list_head_changed_when_consensus_gained'] += head_changed and not native_agree and adapted_agree
                audit['list_head_changed_when_consensus_lost'] += head_changed and native_agree and not adapted_agree
                audit['list_head_changed_without_consensus_switch'] += head_changed and native_agree==adapted_agree
                rows.append(dict(mid=mid,name=label['name'],original_rank=old,final_rank=new,
                                 insertions=int(list_out[mid]!=panel_data['native'][mid]),forward_rank=f))
            frame = pd.DataFrame(rows)
            metrics = summarize(frame)
            metrics['forward_top1'] = int(frame.forward_rank.eq(1).sum())
            metrics['forward_top25'] = int(frame.forward_rank.le(25).sum())
            metrics['leaders_gained'] = frame[frame.original_rank.ne(1)&frame.final_rank.eq(1)].name.tolist()
            metrics['leaders_lost'] = frame[frame.original_rank.eq(1)&frame.final_rank.ne(1)].name.tolist()
            metrics['leader_audit'] = dict(audit)
            total[arm] = metrics
        results[panel] = dict(arms=total,windows={k:v for k,v in panel_data.items() if isinstance(v,int)})
    freeze(OUT/'results.json',results)
    print(results,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        {'plan':plan,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
