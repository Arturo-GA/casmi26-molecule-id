"""Compare the portable rule with the frozen blind agreement and final list order."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import pandas as pd

from build import HERE, ROOT, digest


sys.path.insert(0, str(HERE/'runtime'))
from metric_key import metric_key

KEY = lru_cache(maxsize=50000)(metric_key)
PANELS = {
    'rypar': (ROOT/'exp03/base531/results', 5),
    'ciead': (ROOT/'exp03/base531/ciead/results', 7),
    'myco': (ROOT/'exp07/base531/results', 2),
}
FROZEN = ROOT / 'exp11/results/retrieval/msg-aug'


def serialize(votes):
    return (json.dumps(votes,sort_keys=True,separators=(',', ':'))+'\n').encode('utf-8')


def check(panel):
    base_dir, n_changed = PANELS[panel]
    prefix = 'myco_native' if panel == 'myco' else f'{panel}_two'
    full = HERE/'checks'/f'{prefix}_full'
    gated = HERE/'checks'/f'{prefix}_gated'
    expected = FROZEN / f'{panel}_agreement.csv'
    stamp = json.loads((FROZEN/f'{panel}_agreement_receipt.json').read_bytes())
    assert digest(expected) == stamp[expected.name]
    full_receipt = json.loads((full/'receipt.json').read_bytes())
    assert full_receipt['query_sha256'] == stamp['casmi_blind_panel.parquet']
    assert (full/'agreement.csv').read_bytes() == expected.read_bytes()
    known = pd.read_csv(expected,dtype=str,keep_default_na=False).set_index('molecule_id')
    vote_dict = known.metric_key.to_dict()
    assert (full/'votes.json').read_bytes() == serialize(vote_dict)
    result = dict(raw_agreement_byte_parity=True, raw_votes_dict_byte_parity=True, raw_votes=len(known),
                  raw_votes_sha256=digest(full/'votes.json'), agreement_csv_sha256=digest(expected),
                  full_runtime_seconds=full_receipt['elapsed_seconds'])
    if (base_path := base_dir/'replay_ranked.csv').is_file() and n_changed is not None:
        receipt = json.loads((base_dir/'replay_audit.json').read_bytes())
        assert digest(base_path) == full_receipt['base_sha256'] == receipt['final_sha']
        raw_base = pd.read_csv(base_path,dtype=str,keep_default_na=False)
        assert raw_base.molecule_id.is_unique
        changed = {}
        rows = []
        for mid, s in raw_base.itertuples(index=False):
            if mid in vote_dict:
                key = vote_dict[mid]
                native = [x.strip() for x in s.split(';') if x.strip()]
                keyed = [(x,KEY(x)) for x in native]
                if keyed[0][1] != key:
                    match = next((x for x,k in keyed if k == key), known.at[mid,'smiles'])
                    assert KEY(match) == key
                    s = ';'.join(([match] + [x for x,k in keyed if k != key])[:25])
                    changed[mid] = key
            rows.append((mid,s))
        expected_csv = pd.DataFrame(rows,columns=['molecule_id','smiles']).to_csv(index=False,lineterminator='\n').encode('utf-8')
        assert len(changed) == n_changed
        for folder in (full,gated):
            assert expected_csv == (folder/'submission.csv').read_bytes()
            assert (folder/'promotions.json').read_bytes() == serialize(changed)
        gate = json.loads((gated/'receipt.json').read_bytes())
        difference = {mid:key for mid,key in vote_dict.items() if mid not in changed}
        gated_votes = json.loads((gated/'votes.json').read_bytes())
        assert gated_votes == changed
        assert all(KEY(raw_base.set_index('molecule_id').at[mid,'smiles'].split(';',1)[0].strip()) == key
                   for mid,key in difference.items())
        result.update(promotions=n_changed, effective_promotions_sha256=digest(gated/'promotions.json'),
                      base_and_all_lists_byte_parity=True, gated_and_full_output_byte_parity=True,
                      official_base_sha256=receipt['final_sha'], output_sha256=digest(gated/'submission.csv'),
                      gated_runtime_seconds=gate['elapsed_seconds'], unchanged_top1_skipped=len(difference),
                      full_historical_queries=full_receipt['historical_queries'],
                      gated_historical_queries=gate['historical_queries'])
    print(panel,json.dumps(result),flush=True)
    (HERE/'checks'/f'{panel}_two_parity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PANELS)
    check(p.parse_args().panel)
