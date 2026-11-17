"""Freeze public-development grouping and candidates before spectrum features."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import collections as C
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'msn_supervision_20261116'
sys.path.insert(0, str(SOURCE))
import census as common
from rdkit import Chem, RDLogger, __version__
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
CPU0, WALL0 = time.process_time(), time.monotonic()

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

def main():
    (HERE/'data').mkdir(parents=True, exist_ok=True)
    summary = json.loads((SOURCE/'summary.json').read_text())
    null_summary = json.loads((SOURCE/'null_summary.json').read_text())
    sources = {'metadata.jsonl': summary['metadata_sha256'],
               'structure_mapping.json': summary['structure_mapping_sha256'],
               'null_census_per_tree.json': null_summary['per_tree_sha256']}
    for filename, expected in sources.items():
        assert common.sha(SOURCE/'data'/filename) == expected
    structures = json.loads((SOURCE/'data/structure_mapping.json').read_text())
    by_smiles = {r['source_smiles']: r for r in structures}
    identities = {}
    for r in structures:
        mol = Chem.MolFromSmiles(r['metric_smiles']); assert mol is not None
        mk = r['metric_key']
        ident = identities.setdefault(mk, {'metric_key':mk, 'formulas':set(), 'canonical_smiles':set(), 'murckos':set(), 'aliases':0})
        ident['formulas'].add(rdMolDescriptors.CalcMolFormula(mol))
        ident['canonical_smiles'].add(Chem.MolToSmiles(mol, isomericSmiles=False))
        ident['murckos'].add(r['murcko']); ident['aliases'] += 1
    parent = {mk:mk for mk in identities}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a,b):
        a,b = find(a), find(b)
        if a != b: parent[max(a,b)] = min(a,b)
    seen = {}
    link_counts = C.Counter()
    def link(kind, value, mk):
        if value is None: return
        token = (kind, value)
        if token in seen and seen[token] != mk:
            link_counts[kind] += 1; union(mk, seen[token])
        else: seen[token] = mk
    for mk,r in identities.items():
        for sc in r['murckos']: link('murcko',sc,mk)
    rows = 0
    for line in (SOURCE/'data/metadata.jsonl').open(encoding='utf-8'):
        r = json.loads(line); rows += 1
        if rows % 1000 == 0: common.guard()
        mk = by_smiles[r['smiles']]['metric_key']
        link('published_inchikey',r['inchikey'],mk)
        link('published_smiles',r['smiles'],mk)
        usis = r.get('usi',[]); usis = [usis] if isinstance(usis,str) else usis
        for u in usis: link('usi',u,mk)
        if r['num_peaks'] > 0:
            link('peaks_sha256',r['peaks_sha256'],mk)
            link('normalized_peaks_sha256',r['normalized_peaks_sha256'],mk)
    components = C.defaultdict(list)
    for mk in identities: components[find(mk)].append(mk)
    component_records = []
    for keys in components.values():
        keys = sorted(keys); component_id = digest(keys)
        split = 'heldout' if int(hashlib.sha256(('E09-C1-split-v1|'+component_id).encode()).hexdigest(),16)%5 == 0 else 'train'
        component_records.append({'component_id':component_id,'split':split,'identities':keys})
        for mk in keys: identities[mk].update(component_id=component_id, split=split)
    connected, effective012, effective19 = set(),set(),set()
    tree_rows = json.loads((SOURCE/'data/null_census_per_tree.json').read_text())
    for r in tree_rows:
        mk=r['metric_key']; connected.add(mk)
        if any(n['effective'] for n in r['nulls'] if n['seed'] in (0,1,2)): effective012.add(mk)
        if any(n['effective'] for n in r['nulls']): effective19.add(mk)
    pools=C.defaultdict(list)
    for mk,r in identities.items():
        r['unambiguous'] = len(r['formulas']) == len(r['canonical_smiles']) == 1
        if r['unambiguous']: pools[next(iter(r['formulas']))].append(mk)
    for mk,r in identities.items():
        r['connected'] = mk in connected
        r['effective_null_012'] = mk in effective012
        r['effective_null_19'] = mk in effective19
        r['candidates'] = sorted(pools[next(iter(r['formulas']))]) if r['unambiguous'] else []
        r['ranking_eligible'] = r['unambiguous'] and r['connected'] and len(r['candidates']) >= 2
        for key in ('formulas','canonical_smiles','murckos'): r[key]=sorted(r[key])
    counts={}
    for split in ('train','heldout'):
        rows_split=[r for r in identities.values() if r['split']==split]
        eligible=[r for r in rows_split if r['ranking_eligible']]
        counts[split]={
            'all_identities':len(rows_split),
            'components':len({r['component_id'] for r in rows_split}),
            'connected_unambiguous':sum(r['connected'] and r['unambiguous'] for r in rows_split),
            'ranking_eligible':len(eligible),
            'ranking_components':len({r['component_id'] for r in eligible}),
            'ranking_effective_null_012':sum(r['effective_null_012'] for r in eligible),
            'ranking_effective_null_19':sum(r['effective_null_19'] for r in eligible),
            'candidate_count_histogram':dict(sorted(C.Counter(len(r['candidates']) for r in eligible).items()))}
    feasible = counts['train']['connected_unambiguous']>=100 and counts['heldout']['ranking_eligible']>=20 and counts['heldout']['ranking_components']>=5 and counts['heldout']['ranking_effective_null_012']>=10
    save(HERE/'data/identities.json',sorted(identities.values(),key=lambda r:r['metric_key']))
    save(HERE/'data/components.json',sorted(component_records,key=lambda r:r['component_id']))
    result={'status':'FEASIBLE' if feasible else 'INFEASIBLE',
            'scope':'public development; B* exposure UNKNOWN; no spectral scores',
            'rows':rows,'metric_identities':len(identities),'connected_identities':len(connected),
            'effective_null_012_identities':len(effective012),'effective_null_19_identities':len(effective19),
            'ambiguous_identities':sum(not r['unambiguous'] for r in identities.values()),
            'components':len(components),'largest_component_identities':max(map(len,components.values())),
            'cross_identity_link_events':dict(link_counts),'partitions':counts,
            'source_sha256':sources,'identities_sha256':common.sha(HERE/'data/identities.json'),
            'components_sha256':common.sha(HERE/'data/components.json'),
            'protocol_sha256':common.sha(HERE/'PARTITION_PROTOCOL.txt'),'code_sha256':common.sha(__file__),
            'rdkit':__version__,'resources':{'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
                                          'peak_working_set_bytes':common.guard(),'cpu_cores':1,'gpu_hours':0,'cloud_usd':0}}
    save(HERE/'PARTITION.json',result)
    print(json.dumps({k:result[k] for k in ('status','metric_identities','connected_identities','effective_null_012_identities','ambiguous_identities','components','largest_component_identities','partitions','resources')}))

if __name__=='__main__': main()
