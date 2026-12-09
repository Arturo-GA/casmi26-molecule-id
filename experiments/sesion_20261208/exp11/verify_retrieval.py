"""Freeze spectrum-fingerprint and ISDB agreements, then compare with each audited base."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

from formula_gate import BASE, HERE, PANELS, ROOT

sys.path.insert(0, str(ROOT / 'exp09'))
from score_promotions import measure
from evaluate_rescues import evaluate, key, summarize

OUT = HERE / 'results/retrieval/msg-aug'
SIMS = ROOT / 'exp01/results/novel'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    for panel in PANELS:
        spectrum = OUT / f'{panel}_ranked.parquet'
        simulated = SIMS / f'{panel}_lotus_ranked.parquet'
        m = pd.read_parquet(spectrum)
        s = pd.read_parquet(simulated)
        if s.duplicated(['molecule_id', 'metric_key']).any():
            raise ValueError('Duplicated simulator identity')
        s = s[s.score.gt(0)].copy()
        s['unique_rank'] = s.groupby('molecule_id').score.rank(method='max', ascending=False)
        pair = m[m.rank_hi.eq(1)].merge(s[s.unique_rank.eq(1)], on=['molecule_id','metric_key'], validate='one_to_one')
        rows = pair[['molecule_id', 'metric_key', 'smiles_x']].rename(columns={'smiles_x':'smiles'})
        dest = OUT / f'{panel}_agreement.csv'
        contents = rows.sort_values('molecule_id').to_csv(index=False,lineterminator='\n').encode()
        if dest.exists() and dest.read_bytes() != contents:
            raise ValueError('Frozen agreement changed')
        dest.write_bytes(contents)
        files = [spectrum, simulated, dest, HERE/'PROTOCOL_retrieval.md', PANELS[panel]/'blind/casmi_blind_panel.parquet']
        receipt = {p.name:digest(p) for p in files}
        frozen = OUT / f'{panel}_agreement_receipt.json'
        if frozen.exists() and json.loads(frozen.read_bytes()) != receipt:
            raise ValueError('Frozen provenance changed')
        frozen.write_text(json.dumps(receipt, indent=2),encoding='utf-8')


def score(panel):
    path = OUT/f'{panel}_agreement.csv'
    hashes = json.loads((OUT/f'{panel}_agreement_receipt.json').read_bytes())
    queries = PANELS[panel]/'blind/casmi_blind_panel.parquet'
    if digest(path) != hashes[path.name] or digest(queries) != hashes[queries.name]:
        raise ValueError('Changed prediction or panel')
    guesses = pd.read_csv(path)
    labels = pd.read_json(PANELS[panel]/'labels.json')
    truths = labels.set_index('molecule_id').truth_metric_key.to_dict()
    winners = guesses.set_index('molecule_id').metric_key.to_dict()
    correct = {mid for mid,w in winners.items() if w == truths[mid]}
    old = pd.read_parquet(SIMS/f'{panel}_all_proposals.parquet')
    old = old[old.arm.eq('agreement')].set_index('molecule_id').smiles.map(key)
    old_correct = {mid for mid,w in old.items() if w == truths[mid]}
    result = dict(queries=len(labels), proposals=len(winners), exact=len(correct),
                  exact_only_mist_isdb=len(correct-old_correct), exact_only_historical=len(old_correct-correct),
                  vs_base=None)
    base_file = BASE[panel]/'replay_ranked.csv'
    audit_file = BASE[panel]/'replay_audit.json'
    if audit_file.is_file() and base_file.is_file():
        audit = json.loads(audit_file.read_bytes())
        if audit['final_sha'] != digest(base_file) or audit['query_sha'] != digest(queries):
            raise ValueError('Unverified baseline')
        base = pd.read_csv(base_file, dtype=str, keep_default_na=False)
        if not base.molecule_id.is_unique or set(base.molecule_id) != set(truths):
            raise ValueError('Mismatched base')
        pairs, first = measure(base, truths, winners)
        pairs.to_csv(OUT/f'{panel}_agreement_first.csv',index=False)
        hits = set(pairs.loc[pairs.original_rank.eq(0)&pairs.final_rank.gt(0),'molecule_id'])
        tail = evaluate(labels,base,guesses.assign(arm='agreement',rank=1),['agreement'])
        result['vs_base'] = dict(base_sha256=audit['final_sha'], first=first,
                                 tail=summarize(tail[tail.rule.eq('tail')]),
                                 rescued_also_from_global=sorted(hits&old_correct),
                                 unique_rescues=sorted(hits-old_correct))
    (OUT/f'{panel}_agreement_scores.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(panel,json.dumps(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['freeze','score'])
    parser.add_argument('--panel',choices=PANELS)
    args = parser.parse_args()
    if args.step == 'freeze':
        freeze()
    else:
        for name in ([args.panel] if args.panel else PANELS):
            score(name)
