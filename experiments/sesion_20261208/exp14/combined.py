"""Score the frozen conservative composition of direct simulation and virtual fingerprint evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'exp03'),str(ROOT/'exp11')]
from evaluate_rescues import key, rank, summarize
from formula_gate import BASE, PANELS


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    name = parser.parse_args().panel
    out = HERE/name
    v = out/'proposals.parquet'
    d = ROOT/'exp09/outputs'/name/'predictions_blind.json'
    base = BASE[name]/'replay_ranked.csv'
    bsha = digest(base)
    receipt = json.loads((BASE[name]/'replay_audit.json').read_bytes())
    frozen = json.loads((out/'freeze.json').read_bytes())
    direct = json.loads((d.parent/'predictions_manifest.json').read_bytes())
    if not (receipt['final_sha']==bsha==frozen[str(base.relative_to(ROOT))]
            and receipt['query_sha']==direct['query_sha256'] and digest(v)==frozen['proposals']
            and digest(d)==direct['files'][d.name]):
        raise ValueError('Input mismatch')
    virtual = pd.read_parquet(v).query("arm=='real'").set_index('molecule_id').smiles.map(key)
    direct = {mid:key(s) for mid,s in json.loads(d.read_bytes()).items()}
    truth = pd.read_json(PANELS[name]/'labels.json').set_index('molecule_id').truth_metric_key
    records = []
    for mid, s in pd.read_csv(base,keep_default_na=False).itertuples(index=False):
        original = [key(v.strip()) for v in s.split(';') if v.strip()]
        updated = list(original)
        dwin, vwin = direct.get(mid), virtual.get(mid)
        if dwin and dwin not in updated:
            updated = (updated[:24] + [dwin])
        if vwin and vwin not in updated:
            updated = (updated[:4]+[vwin]+updated[4:])[:25]
        records.append(dict(molecule_id=mid,original_rank=rank(original,truth[mid]),final_rank=rank(updated,truth[mid]),
                            insertions=int(updated!=original)))
    pairs = pd.DataFrame(records)
    pairs.to_csv(out/'combined_paired.csv',index=False)
    result = summarize(pairs)
    result.update(rescued_ids=pairs.loc[pairs.original_rank.eq(0)&pairs.final_rank.gt(0),'molecule_id'].tolist(),
                  protocol_sha256=digest(HERE/'COMBINACION.md'))
    (out/'combined_scores.json').write_text(json.dumps(result,indent=2))
    print(name,json.dumps(result),flush=True)


if __name__=='__main__':
    main()
