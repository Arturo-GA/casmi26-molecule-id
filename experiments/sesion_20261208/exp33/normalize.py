"""Normalize legacy aromatic SMILES before scoring the already frozen structures."""

import argparse
from functools import lru_cache
from pathlib import Path

import case


HERE = case.HERE
FINAL = HERE / 'final'


def prepare_rules():
    queries, _, rules, _, _ = case.catalogue()
    raw_queries = queries.copy()
    changed = []
    for text, query in queries.items():
        if query is None:
            continue
        parsed = case.molecule(text)
        if parsed is not None and not parsed.HasSubstructMatch(query):
            # A published legacy SMILES such as C1:C:C:C:C:C:1 denotes aromatic carbons.
            # Its direct SMARTS reading denotes incompatible aliphatic carbons on aromatic bonds.
            queries[text] = parsed
            changed.append(text)
    case.QUERIES = queries
    case.HERE = FINAL
    return rules, changed, raw_queries


def freeze(source, rules, changed, raw_queries):
    assert source['script'] == case.digest(HERE / 'case.py')
    assert source['protocol'] == case.digest(HERE / 'PROTOCOL.md')
    report = {}
    normalized = set(changed)
    affected = {features for features, heads in rules.items() if normalized & heads.keys()}

    @lru_cache(maxsize=350000)
    def old_match(smiles, head):
        return case.molecule(smiles).HasSubstructMatch(raw_queries[head])

    for panel, claim in source['panels'].items():
        previous = HERE / f'{panel}_blind.json'
        assert case.digest(previous) == claim['output']
        blind = case.read(previous)
        for entry in blind.values():
            for arm, activation in entry['activation'].items():
                signatures = (tuple(map(tuple, p)) for p in activation)
                patterns = [signature for signature in signatures if signature in affected]
                if not patterns:
                    continue
                for row in entry['candidates']:
                    old_votes = [max((f1 for head, f1 in rules[p].items() if old_match(row['smiles'], head)), default=0.0)
                                 for p in patterns]
                    new, votes = case.evidence(row['smiles'], patterns, rules)
                    row[arm] = (row[arm][0] + new - sum(old_votes), row[arm][1] + votes - sum(v > 0 for v in old_votes))
                entry['winner'][arm] = case.leader(entry['candidates'], arm)
        out = FINAL / previous.name
        case.save(out, blind)
        report[panel] = {**claim, 'output': case.digest(out)}
        print(panel, 'normalized predictions frozen', flush=True)
    case.save(FINAL / 'freeze.json', {'source': case.digest(HERE / 'freeze.json'), 'normalization': case.digest(Path(__file__)),
                                      'normalized_heads': changed, 'panels': report})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'evaluate'))
    args = parser.parse_args()
    assert case.rdBase.rdkitVersion == '2026.03.3'
    case.RDLogger.DisableLog('rdApp.*')
    FINAL.mkdir(exist_ok=True)
    rules, changed, old_queries = prepare_rules()
    if args.phase == 'freeze':
        freeze(case.read(HERE / 'freeze.json'), rules, changed, old_queries)
    else:
        inputs = case.read(FINAL / 'freeze.json')
        assert inputs['source'] == case.digest(HERE / 'freeze.json')
        assert inputs['normalization'] == case.digest(Path(__file__))
        findings = {}
        for panel, claim in inputs['panels'].items():
            findings[panel] = case.evaluate(panel, claim, rules)
            print(panel, findings[panel]['arms'], flush=True)
        case.save(FINAL / 'results.json', findings)
