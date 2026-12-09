"""Report fingerprint and de novo performance inside and outside the published augmented structure list."""
import json
from pathlib import Path
import sys

import pandas as pd

from formula_gate import HERE, PANELS, ROOT
from score_pilot import load_proposals

sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import summarize


def main():
    exposure = json.loads((HERE/'results/msg_aug_structure_overlap.json').read_bytes())['panel_overlap']
    ranking = HERE/'results/retrieval/msg-aug'
    pilot = HERE/'pilot/msg-aug'
    decoder = HERE/'decoder/msg-aug'
    manifest = json.loads((pilot/'freeze.json').read_bytes())
    denovo = {arm:load_proposals(arm,manifest,decoder) for arm in ('real','control')}
    pilot_ids = {r['mid'] for r in manifest['query_list']}
    report = {}
    for panel, folder in PANELS.items():
        labels = pd.read_json(folder/'labels.json').set_index('molecule_id').truth_metric_key
        exposed = labels.isin(exposure[panel]['keys'])
        top = pd.read_csv(ranking/f'{panel}_comparison.csv').set_index('molecule_id')
        winners = pd.read_csv(ranking/f'{panel}_agreement.csv').set_index('molecule_id').metric_key
        report[panel] = {}
        for split,mask in [('absent',~exposed),('present',exposed)]:
            ids = set(labels[mask].index)
            t = top.loc[top.index.isin(ids)]
            w = winners[winners.index.isin(ids)]
            r = dict(queries=len(ids),truth_in_window=int(t.rank_hi.notna().sum()),
                     rank1=int(t.rank_hi.eq(1).sum()),rank25=int(t.rank_hi.le(25).sum()),
                     agreements=len(w),agreements_correct=int(w.eq(labels.reindex(w.index)).sum()),
                     de_novo_queries=len(ids&pilot_ids),de_novo={})
            for arm,df in denovo.items():
                hits = df[df.molecule_id.isin(ids) & df.key.eq(df.molecule_id.map(labels))]
                r['de_novo'][arm] = dict(anywhere=len(hits),top1=int(hits.rank_hi.eq(1).sum()),top25=int(hits.rank_hi.le(25).sum()))
            first = ranking/f'{panel}_agreement_first.csv'
            if first.exists():
                pairs = pd.read_csv(first)
                sub = pairs[pairs.molecule_id.isin(ids)]
                if not sub.empty:
                    r['against_base_rank1'] = summarize(sub)
            report[panel][split] = r
    out = HERE/'results/msg_aug_stratified.json'
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
