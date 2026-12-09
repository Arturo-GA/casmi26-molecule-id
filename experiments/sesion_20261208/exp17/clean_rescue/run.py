"""Frozen rescue of candidates outside .531 using only ISDB and public MSG-aug."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent / 'competition_candidate/runtime'))
from consensus_runtime import KEY, bank, canonical_bytes, digest, historical_window, inferred_formulas, query_views
from run_exp14 import MODEL_HASH, PROTON, QUERY_COLUMNS, active_bits, encode, formula


MIST = ROOT / 'exp11/models/mist_msg_aug.ckpt'
LIBRARIES = ROOT / 'exp01/data'
RANKS = ROOT / 'exp01/results/novel'
SOURCE = ROOT / 'exp11/results/retrieval/msg-aug'
PANELS = {
    'rypar': (ROOT/'exp03/panel',ROOT/'exp03/base531/results'),
    'ciead': (ROOT/'exp03/panel/ciead',ROOT/'exp03/base531/ciead/results'),
    'myco': (ROOT/'exp07/myco_panel',ROOT/'exp07/base531/results'),
}


def lock(path,value):
    data = canonical_bytes(value)
    if path.is_file() and path.read_bytes() != data:
        raise ValueError(f'Changed frozen output {path}')
    path.write_bytes(data)


def inputs(panel):
    folder, result = PANELS[panel]
    q, base, isdb = folder/'blind/casmi_blind_panel.parquet',result/'replay_ranked.csv',RANKS/f'{panel}_lotus_ranked.parquet'
    replay = json.loads((result/'replay_audit.json').read_bytes())
    reference = json.loads((SOURCE/f'{panel}_agreement_receipt.json').read_bytes())
    assert digest(q) == replay['query_sha'] == reference['casmi_blind_panel.parquet']
    assert digest(base) == replay['final_sha'] and digest(isdb) == reference[isdb.name]
    assert digest(MIST) == MODEL_HASH
    catalog_manifest = json.loads((ROOT/'exp01/competition_candidate/isdb_manifest.json').read_bytes())['index_sha256']
    for name, expected in catalog_manifest.items():
        assert digest(LIBRARIES/name) == expected
    tracked = [q,base,isdb,MIST,HERE/'PROTOCOL.md',Path(__file__)]
    return q,base,isdb,{str(p.relative_to(ROOT)):digest(p) for p in tracked}


def first_missing(frame, keys):
    if frame.empty:
        return None
    rank = frame.score.rank(method='max',ascending=False)
    eligible = frame[rank.le(5) & frame.score.gt(0) & ~frame.metric_key.isin(keys)]
    if eligible.empty:
        return None
    best = eligible[eligible.score.eq(eligible.score.max())]
    if len(best) == 1:
        return best.iloc[0].metric_key
    return None


def mist_rank(query, hist, features, formulas, only, keys):
    mass = query[query.adduct.eq('[M+H]+')].groupby('molecule_id').precursor_mz.median()
    groups = dict(tuple(hist.groupby('molecule_id')))
    real, control = {}, {}
    for mid in features.index:
        if mid not in only or len(features)<2:
            continue
        donor = min((d for d in features.index if d != mid),key=lambda d:(abs(mass[mid]-mass[d]),d))
        entries = [(r.metric_key, active_bits(r.smiles)) for r in groups[mid].itertuples()
                   if formula(r.smiles)[0] == formulas[mid]]
        entries = [(k,b) for k,b in entries if len(b)]
        for dst, token in ((real,mid),(control,donor)):
            p = features.loc[token].to_numpy(dtype=np.float32)
            norm = np.linalg.norm(p)
            if norm == 0:
                continue
            f = pd.DataFrame([(k,float(p[b].sum()/(norm*np.sqrt(len(b))))) for k,b in entries],
                             columns=['metric_key','score'])
            dst[mid] = first_missing(f,keys[mid])
    return real,control


def polarity(query, only, keys):
    views = query_views(query)
    pos_bank = bank(LIBRARIES/'lotus_pos')
    neg_bank = bank(LIBRARIES/'lotus_neg')
    eligible = {m:(mass,v) for m,(mass,v) in views.items() if 'pos' in v and 'neg' in v and m in only}
    if not eligible:
        return {},{}
    order = sorted(eligible,key=lambda m:(eligible[m][0],m))
    def calc(queries, mode, catalogue):
        frame = historical_window(queries,{mode:catalogue})
        return {mid:first_missing(group,keys[mid]) for mid,group in frame.groupby('molecule_id')}
    positive = calc(eligible,'pos',pos_bank)
    negative = calc(eligible,'neg',neg_bank)
    swapped = {}
    if len(order)>1:
        for m,d in zip(order,order[1:]+order[:1],strict=True):
            mass = eligible[m][0]
            delta = mass-eligible[d][0]
            swapped[m] = (mass,{'neg':[(mz+delta,w) for mz,w in eligible[d][1]['neg']]})
    control = calc(swapped,'neg',neg_bank)
    def agree(other):
        return {m:positive[m] for m in positive if positive[m] and positive[m]==other.get(m)}
    return agree(negative),agree(control)


def predict(panel, out):
    q,base_path,isdb_path,sha = inputs(panel)
    queries = pd.read_parquet(q,columns=QUERY_COLUMNS)
    base = pd.read_csv(base_path,dtype=str,keep_default_na=False)
    hist = pd.read_parquet(isdb_path)
    hist = hist[['molecule_id','metric_key','score','smiles']]
    assert base.molecule_id.is_unique and set(base.molecule_id) == set(queries.molecule_id)
    eligible = set(hist.loc[hist.score.gt(0),'molecule_id'])
    keys = {m:{KEY(s.strip()) for s in ss.split(';') if s.strip()} for m,ss in base.itertuples(index=False) if m in eligible}
    choices = {m: first_missing(g,keys.get(m,set())) for m,g in hist.groupby('molecule_id')}
    choices = {m:k for m,k in choices.items() if k}
    formulas = inferred_formulas((hist,hist),queries)
    protonated = queries[queries.adduct.eq('[M+H]+') & (queries.precursor_mz-PROTON).between(157,500)].copy()
    protonated['formula'] = protonated.molecule_id.map(formulas)
    protonated = protonated.dropna(subset=['formula'])
    features, _ = encode(protonated,MIST,'cuda:0',out)
    mist, donor = mist_rank(queries,hist,features,formulas,choices,keys)
    dual, swapped = polarity(queries,choices,keys)
    def confirm(observed):
        return {mid:k for mid,k in choices.items() if k==observed.get(mid)}
    arms = {name: {m:dict(metric_key=k,smiles=hist.loc[hist.molecule_id.eq(m) & hist.metric_key.eq(k),'smiles'].item())
                  for m,k in values.items()} for name,values in
            [('isdb',choices),('mist',confirm(mist)),('mist_control',confirm(donor)),
             ('dual',confirm(dual)),('dual_control',confirm(swapped))]}
    payload = dict(hashes=sha, eligible_isdb=len(choices), formula_mist_encoded=len(features), arms=arms)
    lock(out/'predictions.json',payload)
    print(panel,digest(out/'predictions.json'),{a:len(v) for a,v in arms.items()},flush=True)


def score(panel,out):
    q,base_path,isdb_path,hashes = inputs(panel)
    predicted = json.loads((out/'predictions.json').read_bytes())
    assert predicted['hashes'] == hashes
    src,_ = PANELS[panel]
    labels = pd.read_json(src/'labels.json').set_index('molecule_id')
    ordered = pd.read_csv(base_path,dtype=str,keep_default_na=False).set_index('molecule_id')
    previous = pd.read_csv(SOURCE/f'{panel}_agreement_first.csv').set_index('molecule_id').original_rank
    overlap = json.loads((ROOT/'exp11/results/msg_aug_structure_overlap.json').read_bytes())
    exposed = set(overlap['panel_overlap'][panel]['keys'])
    expected = labels.truth_metric_key
    hist = pd.read_parquet(isdb_path)
    hist = hist[hist.score.gt(0)].copy()
    hist['rank_hi'] = hist.groupby('molecule_id').score.rank(method='max',ascending=False)
    exact = hist[hist.metric_key.eq(hist.molecule_id.map(expected))].set_index('molecule_id').rank_hi
    missed = previous.index[previous.eq(0)]
    actual = exact.reindex(missed)
    coverage = dict(missed=len(missed), any_positive=int(actual.notna().sum()),
                    top25=int(actual.le(25).sum()), top5=int(actual.le(5).sum()))
    report = {}
    for name,proposals in predicted['arms'].items():
        tally = Counter(added=0, rescued=0, lost=0, rescued_outside_synthetic_inventory=0)
        change = []
        for m in ordered.index:
            before, truth = previous[m], expected[m]
            after = before
            if r := proposals.get(m):
                existing = [KEY(s.strip()) for s in ordered.at[m,'smiles'].split(';') if s.strip()]
                assert r['metric_key'] not in existing and KEY(r['smiles']) == r['metric_key']
                tally['added'] += 1
                if r['metric_key'] == truth:
                    assert before == 0
                    after = min(25,len(existing)+1)
                    tally['rescued']+=1
                    tally['rescued_outside_synthetic_inventory'] += truth not in exposed
                elif before == 25:
                    after = 0
                    tally['lost']+=1
            change.append((1/after if after else 0) - (1/before if before else 0))
        report[name] = dict(**tally,delta_mrr=float(np.mean(change)))
    result = dict(n=len(previous),prediction_sha256=digest(out/'predictions.json'),coverage=coverage,arms=report)
    lock(out/'results.json',result)
    print(panel,json.dumps(result),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PANELS)
    p.add_argument('phase',choices=['predict','score'])
    a=p.parse_args()
    dest=HERE/a.panel
    dest.mkdir(exist_ok=True)
    globals()[a.phase](a.panel,dest)
