"""Compute exact official tie ranges for frozen spectral hits and donor hits."""

import json

import pyarrow.parquet as pq
from rdkit import RDLogger

from census import CATALOGUE, HERE, PANELS, ROOT, digest, product


def conditional_rank(ways, truth, cutoff, score_index, parts, known):
    scores = {}
    for path in ways:
        if path[score_index] < cutoff:
            continue
        core, acyl = parts['cores'][path[0]], parts['acyls'][path[1]]
        candidate = product(core['smiles'], acyl['smiles'])
        if candidate and candidate[0] not in known and abs(candidate[2]-core['mass']-acyl['mass']) < 1e-6:
            key = candidate[0]
            scores[key] = max(scores.get(key,0.),path[score_index])
    exact = scores[truth]
    return [1 + sum(score>exact for score in scores.values()),sum(score>=exact for score in scores.values())]


def main():
    RDLogger.DisableLog('rdApp.*')
    source = json.loads((HERE/'freeze.json').read_bytes())
    parts_path = HERE/'parts.json'
    assert digest(parts_path) == source['parts_sha']
    parts = json.loads(parts_path.read_bytes())
    evaluation = json.loads((HERE/'results.json').read_bytes())
    known = set(pq.read_table(CATALOGUE,columns=['scorer_key'])['scorer_key'].to_pylist())
    mfsa_provenance = json.loads((ROOT/'exp29/identity_audit.json').read_bytes())['identity']
    out = {}
    for panel in PANELS:
        path = HERE/f'{panel}_blind.jsonl'
        assert digest(path) == source['panels'][panel]['proposals_sha']
        paths = {row['molecule_id']:row['paths'] for line in path.read_bytes().splitlines() if (row:=json.loads(line))}
        ranks = []
        for case in evaluation[panel]['exact']:
            mid = case['molecule_id']
            result = dict(molecule_id=mid, name=case['name'], sample=case['sample'])
            for arm, index in (('spectral',2),('donor',3)):
                score = case['exact_scores'][arm]
                result[arm] = conditional_rank(paths[mid],case['truth'],score,index,parts,known) if score else None
            if panel == 'mfsa':
                result['train_and_refs'] = mfsa_provenance.get(case['truth'],mfsa_provenance.get(case['sample']))
            ranks.append(result)
        out[panel] = ranks
    (HERE/'ranks_exact.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
