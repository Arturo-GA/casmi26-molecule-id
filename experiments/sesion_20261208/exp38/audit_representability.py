"""Post-freeze diagnosis of which known ester products the fixed parts can express."""

from collections import Counter, defaultdict
import json

import pyarrow.parquet as pq
from census import CATALOGUE, HERE, OFFSETS, PANELS, composition, digest, queries
from chemistry import clean, split
from evaluate import exact_paths, packed_composition
from rdkit import RDLogger
from rdkit.Chem import Descriptors


def main():
    RDLogger.DisableLog('rdApp.*')
    frozen = json.loads((HERE/'freeze.json').read_bytes())
    assert frozen['source_sha'] == digest(CATALOGUE)
    for panel, stamp in frozen['panels'].items():
        assert digest(HERE/f'{panel}_blind.jsonl') == stamp['proposals_sha']
    parts_path = HERE/'parts.json'
    assert frozen['parts_sha'] == digest(parts_path)
    parts = json.loads(parts_path.read_bytes())
    stock_core = {(r['domain'],r['smiles']) for r in parts['cores']}
    stock_acyl = {(r['domain'],r['smiles']) for r in parts['acyls']}
    acyl_by_formula = defaultdict(list)
    for row in parts['cores']+parts['acyls']:
        row['counts'] = packed_composition(row)
    for idx, row in enumerate(parts['acyls']):
        acyl_by_formula[row['domain'],row['counts']].append((idx,row['mass']))
    known = set(pq.read_table(CATALOGUE,columns=['scorer_key'])['scorer_key'].to_pylist())
    counts = {}
    truncated_matches = []
    for panel, path in PANELS.items():
        labels = json.loads((path/'labels.json').read_bytes())
        out = HERE/f'{panel}_evaluated.jsonl'
        evaluated = {r['molecule_id']:r for line in out.read_text(encoding='utf-8').splitlines() if (r:=json.loads(line))}
        masses = {mid:[s.precursor-OFFSETS[s.adduct] for s in scans] for mid,scans in
                  queries(path/'blind/casmi_blind_panel.parquet').items()}
        tallies = Counter()
        for label in labels:
            key = label['truth_metric_key']
            if key in known:
                tallies['already_in_source'] += 1
                continue
            tallies['outside_source'] += 1
            mol = clean(label['smiles'])
            mid = label['molecule_id']
            if evaluated[mid]['truncated'] and mol is not None:
                tallies['truncated_outside_source'] += 1
                required = Counter(dict(composition(mol)))
                target_mass = Descriptors.ExactMolWt(mol)
                compatible_mass = [mass for mass in masses[mid] if abs(target_mass-mass) <= mass*1e-5]
                if compatible_mass:
                    ways = []
                    for core_index, core in enumerate(parts['cores']):
                        stencil = Counter(required)
                        stencil.subtract(dict(core['counts']))
                        if min(stencil.values()) < 0:
                            continue
                        remainder = tuple(sorted((element,count) for element,count in stencil.items() if count))
                        for acyl_index, acyl_mass in acyl_by_formula[core['domain'],remainder]:
                            if any(abs(core['mass']+acyl_mass-mass) <= mass*1e-5 for mass in compatible_mass):
                                ways.append((core_index,acyl_index,0.,0.))
                    found = exact_paths(ways,key,mol,parts)
                    if found:
                        tallies['truncated_recoverable_by_mass_ceiling'] += 1
                        truncated_matches.append(dict(panel=panel,molecule_id=mid,name=label['name'],key=key,
                                                      exact_paths=found))
            cuts = list(split(mol)) if mol is not None else []
            if not cuts:
                tallies['without_supported_ester'] += 1
                continue
            tallies['supported_ester'] += 1
            possible = [(name, core, acyl) for name,core,acyl,_,_ in cuts
                        if (name,core) in stock_core and (name,acyl) in stock_acyl]
            if possible:
                tallies['both_parts'] += 1
                mass = Descriptors.ExactMolWt(mol)
                if any(abs(mass-x) <= x*1e-5 for x in masses[mid]):
                    tallies['both_parts_and_mass'] += 1
                    if not evaluated[mid]['exact_mass']:
                        tallies['representable_but_not_generated'] += 1
                else:
                    tallies['both_parts_without_mass'] += 1
            elif any((name,core) in stock_core for name,core,*_ in cuts):
                tallies['known_core_without_eligible_novel_acyl'] += 1
            else:
                tallies['missing_core'] += 1
        counts[panel] = tallies
    result = dict(panels=counts,truncated_matches=truncated_matches)
    (HERE/'representability.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(counts,indent=2),flush=True)


if __name__ == '__main__':
    main()
