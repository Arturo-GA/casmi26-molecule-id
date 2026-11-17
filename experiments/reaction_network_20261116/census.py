"""SL04 stage1: structural opportunity census, without reading query answers."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[n]='1'
import ast
import collections
import ctypes
from ctypes import wintypes
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
CPU_START,WALL_START=time.process_time(),time.monotonic()
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.GetCurrentProcess.restype=wintypes.HANDLE
kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
kernel.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
handle=kernel.GetCurrentProcess();pmask,smask=ctypes.c_size_t(),ctypes.c_size_t()
assert kernel.GetProcessAffinityMask(handle,ctypes.byref(pmask),ctypes.byref(smask))
AFFINITY=pmask.value&-pmask.value
assert kernel.SetProcessAffinityMask(handle,ctypes.c_size_t(AFFINITY))
class Memory(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_ws','working_set','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
get_memory=ctypes.WinDLL('psapi').GetProcessMemoryInfo
get_memory.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
MAX_RSS=0
def guard():
    global MAX_RSS
    m=Memory();m.cb=ctypes.sizeof(m);assert get_memory(handle,ctypes.byref(m),m.cb)
    MAX_RSS=max(MAX_RSS,m.working_set)
    assert MAX_RSS<1900*1024**2 and time.process_time()-CPU_START<1200
from rdkit import Chem,RDLogger,__version__ as RDKIT
from rdkit.Chem import rdMolDescriptors as D
from rdkit.Chem.MolStandardize import rdMolStandardize
assert RDKIT=='2026.03.3'
RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results';OUT.mkdir(exist_ok=True)
SL01=ROOT/'experiments/signal_limits_20261116/results'
AA_SOURCE=ROOT/'experiments/claude_conjugados_aa_20261106/run.py'
sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
from metric_key import metric_key
metric_key=lru_cache(maxsize=32768)(metric_key)
CANON=rdMolStandardize.TautomerEnumerator()
AMIDE=Chem.MolFromSmarts('[C](=[O])-[N]')
IMIDIC=Chem.MolFromSmarts('[C]([O;H1])=[N]-[C]')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
    p=OUT/n;p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');return p
def smi(m):
    m=Chem.Mol(m);Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)
def formula(m):return D.CalcMolFormula(m)
def adjacency(m):
    return (tuple(a.GetAtomicNum() for a in m.GetAtoms()),tuple(sorted(tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds())))
def normalize(text):
    original=Chem.MolFromSmiles(text);assert original is not None
    m=Chem.RWMol(original)
    for c,o,n,_ in original.GetSubstructMatches(IMIDIC):
        m.GetBondBetweenAtoms(c,o).SetBondType(Chem.BondType.DOUBLE)
        m.GetBondBetweenAtoms(c,n).SetBondType(Chem.BondType.SINGLE)
        for i in (o,n):m.GetAtomWithIdx(i).SetNumExplicitHs(0);m.GetAtomWithIdx(i).SetNoImplicit(False)
    m=m.GetMol();Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
    assert formula(m)==formula(original) and Chem.GetFormalCharge(m)==Chem.GetFormalCharge(original)
    assert metric_key(text)==metric_key(smi(m))
    return m
def site_signature(acid,site):
    acid=Chem.Mol(acid);Chem.RemoveStereochemistry(acid)
    for a in acid.GetAtoms():a.SetAtomMapNum(0)
    canonical=CANON.Canonicalize(acid)
    assert adjacency(canonical)==adjacency(acid), 'Atom transfer across tautomer canonicalization failed'
    assert formula(canonical)==formula(acid)
    parent_key=Chem.MolToInchiKey(canonical)[:14]
    marked=Chem.Mol(canonical);marked.GetAtomWithIdx(site).SetAtomMapNum(1)
    site_smiles=Chem.MolToSmiles(marked,canonical=True,isomericSmiles=False)
    return dict(parent_key=parent_key,site_smiles=site_smiles,parent_smiles=smi(canonical),parent_formula=formula(canonical),
                signature=parent_key+'|'+site_smiles)
@lru_cache(maxsize=8192)
def decompose(text,aa_key,aa_mass):
    m=normalize(text);records={}
    for c,_,n in m.GetSubstructMatches(AMIDE):
        bond=m.GetBondBetweenAtoms(c,n)
        if bond.IsInRing():continue
        rw=Chem.RWMol(m);rw.RemoveBond(c,n);o=rw.AddAtom(Chem.Atom('O'));rw.AddBond(c,o,Chem.BondType.SINGLE)
        cut=rw.GetMol();Chem.SanitizeMol(cut)
        atom_mapping=[];frags=Chem.GetMolFrags(cut,asMols=True,sanitizeFrags=True,fragsMolAtomMapping=atom_mapping)
        if len(frags)!=2:continue
        ci=next(i for i,g in enumerate(atom_mapping) if c in g);ni=next(i for i,g in enumerate(atom_mapping) if n in g)
        if ci==ni:continue
        acid,amine=frags[ci],frags[ni]
        if abs(D.CalcExactMolWt(amine)-aa_mass)>0.0001 or metric_key(smi(amine))!=aa_key:continue
        site=atom_mapping[ci].index(c);record=site_signature(acid,site)
        record.update(amine_key=aa_key,amine_smiles=smi(amine))
        records[record['signature']]=record
    return sorted(records.values(),key=lambda x:x['signature'])
def components(nodes,edges):
    adjacent={x:set() for x in nodes}
    for u,v in edges:adjacent[u].add(v);adjacent[v].add(u)
    out=[];left=set(nodes)
    while left:
        stack=[min(left)];seen=set()
        while stack:
            x=stack.pop()
            if x in seen:continue
            seen.add(x);stack.extend(adjacent[x]-seen)
        left-=seen;out.append(sorted(seen))
    return sorted(out,key=lambda c:(-len(c),c))
def main():
    tree=ast.parse(AA_SOURCE.read_text(encoding='utf-8'))
    aa=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='AA' for t in n.targets))
    aa_info={name:(metric_key(text),D.CalcExactMolWt(Chem.MolFromSmiles(text))) for name,text in aa.items()}
    candidates=json.loads((SL01/'candidate_scores.json').read_text(encoding='utf-8'))
    assert len(candidates)==67 and sum(map(len,candidates.values()))==1820
    manifest=dict(protocol_sha256=sha(HERE/'CENSUS_PROTOCOL.txt'),code_sha256=sha(__file__),candidate_scores_sha256=sha(SL01/'candidate_scores.json'),
        sl01_manifest_sha256=sha(SL01/'MANIFEST.json'),aa_source_sha256=sha(AA_SOURCE),rdkit=RDKIT,cpu_affinity_bitmask=AFFINITY,
        labels_accessed=False,scope='Fixed outcome-selected SL01 development panel67; chemistry census only')
    save('CENSUS_MANIFEST.json',manifest)
    inventory={};signature_members=collections.defaultdict(list);permutation_blocks=[]
    for mid,cc in sorted(candidates.items()):
        guard();out=[];blocks=collections.defaultdict(list)
        for c in cc:
            parts=decompose(c['smiles'],*aa_info[c['aa']])
            rec=dict(key=c['key'],aa=c['aa'],formula=formula(Chem.MolFromSmiles(c['smiles'])),decompositions=parts)
            out.append(rec)
            for p in parts:signature_members[p['signature']].append((mid,c['key'],c['aa']))
            if len(parts)==1:blocks[(parts[0]['parent_key'],c['aa'],rec['formula'])].append(rec)
        inventory[mid]=out
        for (parent,a,f),block in blocks.items():
            if len({r['decompositions'][0]['signature'] for r in block})>=2:
                permutation_blocks.append(dict(molecule_id=mid,parent_key=parent,aa=a,formula=f,candidate_keys=[r['key'] for r in block]))
    # Independent structural tests: symmetric sites, positional distinction, tautomer equivalence.
    symmetric=Chem.MolFromSmiles('O=C(O)CCC(=O)O')
    carboxyl=Chem.MolFromSmarts('[C](=O)[O;H1]')
    sites=[m[0] for m in symmetric.GetSubstructMatches(carboxyl)]
    assert len(sites)==2 and site_signature(symmetric,sites[0])['signature']==site_signature(symmetric,sites[1])['signature']
    casekeys=[('R10Q_65b04a7d752eebf0e33f',['UQPQIRGNAGAUEP','WVKLQKJFDAQFSA']),('R10Q_fe47b6e206248f76469d',['LWLKRYQQMUAOPP','RAHDFOOCLQOHGB'])]
    for mid,keys in casekeys:
        pair=[r for r in inventory[mid] if r['key'] in keys]
        assert len(pair)==2 and all(len(r['decompositions'])==1 for r in pair)
        assert pair[0]['decompositions'][0]['parent_key']==pair[1]['decompositions'][0]['parent_key']
        assert pair[0]['decompositions'][0]['signature']!=pair[1]['decompositions'][0]['signature']
        for c in candidates[mid]:
            if c['key'] in keys:
                assert decompose(c['smiles'],*aa_info[c['aa']])==decompose(smi(normalize(c['smiles'])),*aa_info[c['aa']])
    edges=set();edge_signatures=collections.defaultdict(set)
    for signature,members in signature_members.items():
        for (u,_,a),(v,_,b) in itertools.combinations(members,2):
            if u==v or a==b:continue
            edge=tuple(sorted((u,v)));edges.add(edge);edge_signatures[edge].add(signature)
    groups=components(sorted(candidates),edges)
    adjacent={m:set() for m in candidates}
    for u,v in edges:adjacent[u].add(v);adjacent[v].add(u)
    triangles=sum(len(adjacent[u]&adjacent[v]) for u,v in edges)//3
    inventory_path=save('chemistry_inventory.json',inventory)
    save('potential_edges.json',[dict(u=u,v=v,signature_count=len(edge_signatures[(u,v)])) for u,v in sorted(edges)])
    save('permutation_blocks.json',permutation_blocks)
    histogram=collections.Counter(len(c['decompositions']) for cc in inventory.values() for c in cc)
    guard()
    result=dict(panel_queries=67,pool_candidates=1820,decomposition_count_histogram=dict(sorted(histogram.items())),
        unique_parent_site_signatures=len(signature_members),potential_aa_replacement_edges=len(edges),components=groups,
        component_sizes=[len(g) for g in groups],isolated_queries=sum(len(g)==1 for g in groups),topological_triangles=triangles,
        topological_cycle_rank=len(edges)-67+len(groups),
        cycle_warning='Topology only. Mass-difference closure is tautological; single-signature equality constraints add no cycle information beyond a spanning tree.',
        permutation_blocks=len(permutation_blocks),permutable_candidate_occurrences=sum(len(b['candidate_keys']) for b in permutation_blocks),
        queries_with_permutation_blocks=len({b['molecule_id'] for b in permutation_blocks}),tests='PASS',labels_accessed=False,
        inventory_sha256=sha(inventory_path),resources=dict(cpu_seconds=time.process_time()-CPU_START,wall_seconds=time.monotonic()-WALL_START,max_observed_rss_mib=MAX_RSS/1024**2,cpu_cores=1,gpu=False))
    save('census.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='components'},ensure_ascii=False),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('CENSUS_INCOMPLETE.json',dict(error=repr(e),cpu_seconds=time.process_time()-CPU_START,wall_seconds=time.monotonic()-WALL_START));raise
