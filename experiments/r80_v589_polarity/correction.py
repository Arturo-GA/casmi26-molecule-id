"""Three-arm, blinded test of candidate-specific fragment evidence."""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from chemistry import ADDUCT, associations, energy, hash_order, motifs, observations, peaks, priority, source_rows
from evaluate import formula, identity
from prepare import CACHE, HERE, save_json, sha

PERMUTATIONS = 99


def measurement(rows, adduct):
    options = []
    for row in rows[rows.adduct.eq(adduct)].itertuples():
        spectrum = peaks(row.precursor_mz,row.ms2_mzs,row.ms2_normalized_intensities)
        if len(spectrum)<5:
            continue
        p = priority(row.collision_energy_ev,row.collision_energy_orig_units,len(spectrum),row.spectrum_id)
        kind, ev = energy(row.collision_energy_ev,row.collision_energy_orig_units)
        options.append((p, dict(peaks=spectrum, prec=float(row.precursor_mz), kind=kind,
                                ce_bin=int(np.floor(ev/10+.5)) if ev is not None else None)))
    return min(options, key=lambda x:x[0])[1] if options else None


def prepare_views(cohort):
    query = pd.read_parquet(CACHE/"queries.parquet")
    views, strata = {}, defaultdict(list)
    by_source = cohort.set_index("query")["source"]
    for mid, rows in query.groupby("molecule_id"):
        pos,neg = (measurement(rows, ADDUCT[sign]) for sign in (1,-1))
        if pos is None or neg is None:
            continue
        views[mid] = (pos,neg)
        strata[(by_source[mid],neg["kind"],neg["ce_bin"])].append((neg["prec"],mid))
    blocks = []
    for entries in strata.values():
        block = []
        for prec,mid in sorted(entries):
            if block and (len(block)>=6 or prec-block[0][0] > max(10.,.05*block[0][0])):
                blocks.append([m for _,m in block])
                block = []
            block.append((prec,mid))
        if block:
            blocks.append([m for _,m in block])
    assert sorted(m for block in blocks for m in block) == sorted(views)
    return views, blocks


def draw_permutations(blocks):
    rng = np.random.default_rng(8041)
    donors = defaultdict(list)
    for _ in range(PERMUTATIONS):
        for block in blocks:
            if len(block)==1:
                donors[block[0]].append(block[0])
                continue
            shuffled = rng.permutation(len(block))
            while np.any(shuffled == np.arange(len(block))):
                shuffled = rng.permutation(len(block))
            for mid,i in zip(block,shuffled):
                donors[mid].append(block[i])
    return donors


def differential(view, rules, rival, leader):
    total, informative = 0., 0
    for product,loss,weight in view["peaks"]:
        a,b = 0.,0.
        for feat in (product,loss):
            for env,association in rules.get(feat,{}).items():
                if env in rival:
                    a = max(a,association)
                if env in leader:
                    b = max(b,association)
        difference = a-b
        total += weight*difference
        informative += difference >= .50
    return float(total), int(informative)


def choose(pos, neg=None):
    winner, best = 1, float("-inf")
    for slot, (score,count) in pos.items():  # original slot order breaks ties
        if neg is not None:
            delta,n = neg[slot]
            score,count = score+delta,count+n
        if count>=2 and score>=.50 and score>best:
            winner,best = slot,score
    return winner


def blind_actions(base, views, blocks, rules):
    donors = draw_permutations(blocks)
    out = {}
    for mid, ranking in base.items():
        null = dict(positive=1, both=1, swaps=[1]*PERMUTATIONS)
        if mid not in views:
            out[mid] = null
            continue
        parent = ranking[0]
        pkey, pf, penv = identity(parent), formula(parent), motifs(parent)
        counter = {}
        if pf and penv:
            for slot,smi in enumerate(ranking[1:5],2):
                if identity(smi) != pkey and formula(smi) == pf:
                    env = motifs(smi)
                    if env and env != penv:
                        counter[slot] = (env-penv,penv-env)
        if not counter:
            out[mid] = null
            continue
        pos = {i:differential(views[mid][0],rules[1],*pair) for i,pair in counter.items()}
        both = {}
        for donor in set(donors[mid]) | {mid}:
            neg = {i:differential(views[donor][1],rules[-1],*pair) for i,pair in counter.items()}
            both[donor] = choose(pos,neg)
        out[mid] = dict(positive=choose(pos), both=both[mid], swaps=[both[d] for d in donors[mid]])
    return out


def reciprocal(keys, truth, slot):
    if slot > 1:
        keys = [keys[slot-1], *keys[:slot-1], *keys[slot:]]
    return next((1./idx for idx,k in enumerate(keys[:25],1) if k==truth), 0.)


def stats(frame):
    deltas = frame[["both_minus_v589","both_minus_positive","both_minus_swapped"]]
    clusters = deltas.groupby(frame.scaffold).sum().to_numpy()
    sizes = frame.groupby("scaffold").size().to_numpy()
    rng = np.random.default_rng(8042)
    samples = rng.integers(len(sizes),size=(2000,len(sizes)))
    distribution = clusters[samples].sum(axis=1)/sizes[samples].sum(axis=1)[:,None]
    ci = np.quantile(distribution,[.025,.975],axis=0)
    return dict(n=len(frame), matched=int(frame.matched.sum()), scaffolds=len(sizes),
                **{k:float(v) for k,v in deltas.mean().items()},
                ci95={key:ci[:,j].tolist() for j,key in enumerate(deltas.columns)},
                mrr25={k:float(frame[k].mean()) for k in ("base","positive","both","swapped_mean")},
                top1_gained=int(((frame.both==1)&(frame.base<1)).sum()),
                top1_lost=int(((frame.both<1)&(frame.base==1)).sum()),
                swaps_action=int(frame["changed"].sum()))


def run_experiment(base_path):
    decision = json.loads((HERE/"headroom.json").read_bytes())
    assert decision["test_signal"] and sha(base_path)==decision["prediction_sha"]
    freeze = json.loads((HERE/"signal_freeze.json").read_bytes())
    for name,digest in freeze["files"].items():
        assert sha(HERE/name) == digest, name
    cols = ["query","source","scaffold","known_prior_scaffold"]
    cohort = pd.read_csv(CACHE/"evaluation_only.csv", usecols=cols)
    selected = source_rows(cohort[["scaffold"]])
    ref = observations(selected)
    rules, ref_stats = {}, {}
    for sign in (1,-1):
        ref_sc = {r[2] for r in ref[sign]}
        assert not ref_sc.intersection(cohort.scaffold) and len(ref[sign]) == len({r[3] for r in ref[sign]})
        rules[sign],ref_stats[sign] = associations(ref[sign])
    base = pd.read_csv(base_path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles
    base = {mid:[s.strip() for s in v.split(";") if s.strip()] for mid,v in base.items()}
    views,blocks = prepare_views(cohort)
    actions = blind_actions(base,views,blocks,rules)
    output = CACHE/"r80_blind_actions.json"
    save_json(output, dict(base_sha=sha(base_path), actions=actions, blocks=blocks, freeze=sha(HERE/"signal_freeze.json")))
    locked = json.loads(output.read_bytes())["actions"]
    matched = {m for b in blocks if len(b)>1 for m in b}
    # Only now join answers. No association or parameter is selected below.
    truth = pd.read_csv(CACHE/"evaluation_only.csv").set_index("query")
    reports, swapped = [], []
    for mid, a in sorted(locked.items()):
        item = truth.loc[mid]
        keys = list(map(identity,base[mid]))
        rr = {s:reciprocal(keys,item.key,s) for s in range(1,min(len(keys),5)+1)}
        assigned = [rr[s] for s in a["swaps"]]
        swapped.append(assigned)
        mean = float(np.mean(assigned))
        p,b = rr[a["positive"]],rr[a["both"]]
        reports.append(dict(query=mid,source=item.source,scaffold=int(item.scaffold),matched=mid in matched,
                            reserve=not item.known_prior_scaffold and hash_order("reserve",item.scaffold)[0]<128,
                            changed=a["both"]!=1,base=rr[1],positive=p,both=b,swapped_mean=mean,
                            both_minus_v589=b-rr[1],both_minus_positive=b-p,both_minus_swapped=b-mean))
    frame = pd.DataFrame(reports)
    assert len(frame)==500 and abs(frame.base.mean()-decision["all"]["mrr25"])<1e-12
    assert frame.both_minus_v589.mean() <= decision["all"]["max_gain"] + 1e-12
    matrix = np.asarray(swapped).mean(axis=0)
    strata = {name:stats(part) for name,part in frame.groupby("source")}
    results = dict(all=stats(frame), by_source=strata, reserve=stats(frame[frame.reserve]),
                   development=stats(frame[~frame.reserve]), matched=stats(frame[frame.matched]) if matched else None,
                   permutation_p=float((1+np.count_nonzero(matrix>=frame.both.mean()-1e-12))/(PERMUTATIONS+1)),
                   reference_fits=ref_stats, usable_pairs=len(views), permutable=len(matched),
                   actions_sha=sha(output), public_leaderboard_measured=False)
    frame.to_csv(HERE/"correction_by_query.csv",index=False,lineterminator="\n")
    save_json(HERE/"correction_results.json",results)
    return results
