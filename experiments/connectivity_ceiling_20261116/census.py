"""SL05A: frozen-seed composition census; no connectivity generation here."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import collections
import csv
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import sys
import time

CPU_START,WALL_START=time.process_time(),time.monotonic()
k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE
k.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
k.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
handle=k.GetCurrentProcess();pmask,smask=ctypes.c_size_t(),ctypes.c_size_t()
assert k.GetProcessAffinityMask(handle,ctypes.byref(pmask),ctypes.byref(smask))
AFFINITY=pmask.value&-pmask.value;assert k.SetProcessAffinityMask(handle,ctypes.c_size_t(AFFINITY))
class Memory(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_ws','working_set','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
gm=ctypes.WinDLL('psapi').GetProcessMemoryInfo;gm.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
MAX_RSS=0
def guard():
    global MAX_RSS
    info=Memory();info.cb=ctypes.sizeof(info);assert gm(handle,ctypes.byref(info),info.cb)
    MAX_RSS=max(MAX_RSS,info.working_set)
    assert MAX_RSS<1900*1024**2 and time.process_time()-CPU_START<120
from rdkit import Chem,RDLogger,__version__ as VERSION
from rdkit.Chem import rdMolDescriptors as D
assert VERSION=='2026.03.3';RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results';OUT.mkdir(exist_ok=True)
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
SL01=ROOT/'experiments/signal_limits_20261116/results/MANIFEST.json'
BASE=R10/'output/r10_baseline_0479.csv'
sys.path.insert(0,str(R10/'upload'))
from metric_key import metric_key,metric_smiles

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(name,obj):
    p=OUT/name;p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');return p
def atom_inventory(mol,heavy=False):
    full=Chem.AddHs(mol)
    counts=collections.Counter((a.GetSymbol(),a.GetIsotope(),a.GetFormalCharge()) for a in full.GetAtoms() if not heavy or a.GetAtomicNum()>1)
    return sorted([[e,isotope,charge,n] for (e,isotope,charge),n in counts.items()])
def describe(text):
    original=Chem.MolFromSmiles(text)
    if original is None:return dict(valid=False,source_smiles=text,reason='parse_failure')
    normalized=metric_smiles(text)
    if not normalized:return dict(valid=False,source_smiles=text,reason='metric_normalization_failure')
    mol=Chem.MolFromSmiles(normalized)
    assert D.CalcMolFormula(mol)==D.CalcMolFormula(original) and Chem.GetFormalCharge(mol)==Chem.GetFormalCharge(original)
    key=metric_key(normalized);assert key==metric_key(text)
    single=[b.GetIdx() for b in mol.GetBonds() if b.GetBondType()==Chem.BondType.SINGLE and not b.GetIsAromatic()]
    n=len(single)
    return dict(valid=True,source_smiles=text,normalized_smiles=normalized,key=key,formula=D.CalcMolFormula(mol),
        formal_charge=Chem.GetFormalCharge(mol),atom_inventory=atom_inventory(mol),heavy_inventory=atom_inventory(mol,True),
        heavy_atoms=mol.GetNumHeavyAtoms(),components=len(Chem.GetMolFrags(mol)),radical_electrons=sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),
        eligible_single_bonds=n,one_cut_states=n,two_cut_states=n*(n-1)//2,
        source_canonical_formula_and_charge_preserved=True)
def main():
    ids=json.loads(SL01.read_text(encoding='utf-8'))['panel_groups']['c3_other'];assert len(ids)==11
    with BASE.open(encoding='utf-8',newline='') as f:baseline={r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(f)}
    seeds={};inferred={}
    for mid in ids:
        guard();assert mid in baseline
        rows=[]
        for rank,text in enumerate(baseline[mid][:25],1):
            guard();rows.append(dict(rank=rank,**describe(text)))
        formula_score=collections.defaultdict(float);first={}
        for row in rows:
            if row['valid']:
                f=row['formula'];formula_score[f]+=1/row['rank'];first.setdefault(f,row['rank'])
        order=sorted(formula_score,key=lambda f:(-formula_score[f],first[f],f))
        inferred[mid]=dict(formula=order[0] if order else None,formula_leader=rows[0].get('formula') if rows else None,
            fixed_rule='maximum sum 1/rank, tie first rank then formula',formula_support=[dict(formula=f,weight=formula_score[f],first_rank=first[f]) for f in order])
        seeds[mid]=rows
    manifest=dict(protocol_sha256=sha(HERE/'CENSUS_PROTOCOL.txt'),code_sha256=sha(__file__),baseline_sha256=sha(BASE),
        sl01_manifest_sha256=sha(SL01),metric_code_sha256=sha(R10/'upload/metric_key.py'),panel=ids,rdkit=VERSION,cpu_affinity=AFFINITY,
        source='historical R10 .479 baseline, not B*',labels_associated=False)
    save('MANIFEST.json',manifest);sp=save('seeds.json',seeds);ip=save('inferred_formula.json',inferred)
    save('SEEDS_FREEZE.json',dict(seeds_sha256=sha(sp),inferred_formula_sha256=sha(ip),manifest_sha256=sha(OUT/'MANIFEST.json'),
        cpu_seconds=time.process_time()-CPU_START,query_answer_association_read=False))
    print('SEEDS_FROZEN',sum(len(x) for x in seeds.values()),flush=True)
    labels={r['molecule_id']:r for r in json.loads((R10/'upload/labels.json').read_text(encoding='utf-8')) if r['molecule_id'] in ids}
    results=[]
    for mid in ids:
        truth=describe(labels[mid]['smiles']);assert truth['key']==labels[mid]['key']
        same_formula=[r['rank'] for r in seeds[mid] if r['valid'] and r['formula']==truth['formula']]
        same_inventory=[r['rank'] for r in seeds[mid] if r['valid'] and r['atom_inventory']==truth['atom_inventory']]
        zero_edit=[r['rank'] for r in seeds[mid] if r.get('key')==truth['key']]
        selected_i=[r['rank'] for r in seeds[mid] if r['valid'] and r['formula']==inferred[mid]['formula']]
        # Formula and atom inventory are necessary conditions, not evidence of graph reachability.
        results.append(dict(molecule_id=mid,truth=truth,inferred_formula=inferred[mid]['formula'],
            inferred_formula_correct=inferred[mid]['formula']==truth['formula'],zero_edit_truth_ranks=zero_edit,
            same_formula_seed_ranks=same_formula,same_atom_inventory_seed_ranks=same_inventory,
            inferred_arm_seed_ranks=selected_i,oracle_arm_seed_ranks=same_formula,
            seed_positions=len(seeds[mid]),valid_seed_positions=sum(r['valid'] for r in seeds[mid]),
            unique_valid_seed_keys=len({r['key'] for r in seeds[mid] if r['valid']}),
            novel_seed_positions_with_necessary_inventory=[r for r in same_inventory if r not in zero_edit]))
    save('per_query_census.json',results)
    guard()
    summary=dict(n_queries=11,seed_positions=sum(len(x) for x in seeds.values()),
        baseline_zero_edit_covered=sum(bool(r['zero_edit_truth_ranks']) for r in results),
        inferred_formula_correct=sum(r['inferred_formula_correct'] for r in results),
        queries_with_any_same_formula_seed=sum(bool(r['same_formula_seed_ranks']) for r in results),
        queries_with_any_same_inventory_seed=sum(bool(r['same_atom_inventory_seed_ranks']) for r in results),
        queries_with_novel_seed_same_inventory=sum(bool(r['novel_seed_positions_with_necessary_inventory']) for r in results),
        required_limit='Necessary composition only; no certificates of one/two reconnections yet.',
        historical_labels_sha256_read_after_freeze=sha(R10/'upload/labels.json'),
        resources=dict(cpu_seconds=time.process_time()-CPU_START,wall_seconds=time.monotonic()-WALL_START,max_observed_rss_mib=MAX_RSS/1024**2,
            cpu_cores=1,gpu=False,cloud_cost_usd=0))
    save('census_summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('CENSUS_INCOMPLETE.json',dict(error=repr(e),cpu_seconds=time.process_time()-CPU_START));raise
