"""SL03: fixed local-partition falsification; read PROTOCOL.txt first."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
import collections
import ctypes
from ctypes import wintypes
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

START_CPU, START_WALL = time.process_time(), time.monotonic()
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.GetCurrentProcess.restype = wintypes.HANDLE
kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
handle = kernel.GetCurrentProcess()
pmask, smask = ctypes.c_size_t(), ctypes.c_size_t()
assert kernel.GetProcessAffinityMask(handle, ctypes.byref(pmask), ctypes.byref(smask))
AFFINITY = pmask.value & -pmask.value
assert kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(AFFINITY))

class Memory(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
        'peak_ws', 'working_set', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]

get_memory = ctypes.WinDLL('psapi').GetProcessMemoryInfo
get_memory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
MAX_RSS = 0

def guard():
    global MAX_RSS
    info = Memory(); info.cb = ctypes.sizeof(info)
    assert get_memory(handle, ctypes.byref(info), info.cb)
    MAX_RSS = max(MAX_RSS, info.working_set)
    assert MAX_RSS < 1900 * 1024**2, 'Memory guard'
    assert time.process_time()-START_CPU < 600, '600s CPU guard'
    assert time.monotonic()-START_WALL < 900, 'Wall-time guard'

import numpy as np
from rdkit import Chem, RDLogger, __version__ as RDKIT_VERSION
RDLogger.DisableLog('rdApp.*')
assert RDKIT_VERSION=='2026.03.3', 'RDKit version pin'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE/'results'; OUT.mkdir(exist_ok=True)
SL02 = ROOT/'experiments/site_localization_20261116/results'
SL01 = ROOT/'experiments/signal_limits_20261116/results'
R10 = ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'
sys.path.insert(0, str(R10))
from metric_key import metric_key

TOL = 0.01
OFFSETS = [-5.117, -3.173, -2.231, -1.619, -1.113, -0.827, -0.613, -0.419, -0.271, -0.137,
           0.137, 0.271, 0.419, 0.613, 0.827, 1.113, 1.619, 2.231, 3.173, 5.117]
MASS = {'C': 12.0, 'H': 1.00782503223, 'N': 14.00307400443, 'O': 15.99491461957, 'S': 31.9720711744}
ELECTRON = 0.000548579909065
WATER = {'H': 2, 'O': 1}
CASES = [dict(molecule_id='R10Q_65b04a7d752eebf0e33f', aa='Met', keys=['UQPQIRGNAGAUEP', 'WVKLQKJFDAQFSA'],
              ref_row=1369489, parent_key='ZDFLHZVTXWIGQV', aa_residue={'C': 5, 'H': 9, 'N': 1, 'O': 1, 'S': 1}),
         dict(molecule_id='R10Q_fe47b6e206248f76469d', aa='Gly', keys=['LWLKRYQQMUAOPP', 'RAHDFOOCLQOHGB'],
              ref_row=1260112, parent_key='MHOZNCAVRHAOKT', aa_residue={'C': 2, 'H': 3, 'N': 1, 'O': 1})]
GLU = Chem.MolFromSmarts('[C:1](=[O:6])([O,N:7])-[C;H1:2]([N:8])-[C;H2:3]-[C;H2:4]-[C:5](=[O:9])-[O,N:10]')
IMIDIC = Chem.MolFromSmarts('[C:1]([O;H1:2])=[N:3]-[C:4]')

def plain(obj):
    if isinstance(obj, dict): return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)): return [plain(v) for v in obj]
    if isinstance(obj, np.generic): return obj.item()
    return obj

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(name, obj):
    path = OUT/name
    path.write_text(json.dumps(plain(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return path

def clean_vector(vector): return {e: int(n) for e, n in sorted(vector.items()) if n}

def add(a, b, sign=1):
    return clean_vector({e: a.get(e, 0)+sign*b.get(e, 0) for e in set(a)|set(b)})

def formula(vector):
    return ''.join(e+(str(vector[e]) if vector[e]!=1 else '') for e in ['C', 'H', 'N', 'O', 'S'] if vector.get(e, 0))

def vector(mol):
    full = Chem.AddHs(mol)
    return clean_vector(collections.Counter(a.GetSymbol() for a in full.GetAtoms()))

def charge(mol): return sum(a.GetFormalCharge() for a in mol.GetAtoms())

def radicals(mol): return sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())

def mass(vec, z=1):
    assert set(vec) <= set(MASS)
    return sum(MASS[e]*n for e, n in vec.items())-z*ELECTRON

def smiles(mol, mapped=False):
    copy = Chem.Mol(mol)
    if not mapped:
        for atom in copy.GetAtoms(): atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(Chem.RemoveHs(copy), canonical=True, isomericSmiles=False)

def normalize(smi):
    original = Chem.MolFromSmiles(smi)
    assert original is not None and charge(original)==0 and radicals(original)==0
    result = Chem.RWMol(original)
    changed = []
    for match in original.GetSubstructMatches(IMIDIC):
        c, o, n, _ = match
        result.GetBondBetweenAtoms(c, o).SetBondType(Chem.BondType.DOUBLE)
        result.GetBondBetweenAtoms(c, n).SetBondType(Chem.BondType.SINGLE)
        for i in (o, n):
            result.GetAtomWithIdx(i).SetNumExplicitHs(0)
            result.GetAtomWithIdx(i).SetNoImplicit(False)
        changed.append([c, o, n])
    result = result.GetMol(); Chem.SanitizeMol(result)
    assert vector(original)==vector(result) and charge(result)==0 and radicals(result)==0
    assert metric_key(smi)==metric_key(smiles(result)), 'Tautomer metric equivalence failure'
    for atom in result.GetAtoms(): atom.SetAtomMapNum(atom.GetIdx()+1)
    return result, changed

def map_indices(mol): return {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}

def glu_mapping(mol):
    matches = mol.GetSubstructMatches(GLU)
    assert len(matches)==1, f'Expected one Glu skeleton, found{len(matches)}'
    mapping = {a.GetAtomMapNum(): matches[0][a.GetIdx()] for a in GLU.GetAtoms()}
    ends = [(mapping[1], mapping[7]), (mapping[5], mapping[10])]
    amides = [(c, x) for c, x in ends if mol.GetAtomWithIdx(x).GetSymbol()=='N']
    acids = [(c, x) for c, x in ends if mol.GetAtomWithIdx(x).GetSymbol()=='O' and mol.GetAtomWithIdx(x).GetTotalNumHs()==1]
    assert len(amides)==1 and len(acids)==1
    c, n = amides[0]
    cut = Chem.RWMol(mol); cut.RemoveBond(c, n)
    fragments = Chem.GetMolFrags(cut, asMols=False, sanitizeFrags=False)
    aa_indices = next(set(f) for f in fragments if n in f)
    assert c not in aa_indices
    return dict(chain_maps=[mol.GetAtomWithIdx(mapping[k]).GetAtomMapNum() for k in range(1, 6)],
        aa_maps=sorted(mol.GetAtomWithIdx(i).GetAtomMapNum() for i in aa_indices),
        amide_c_map=mol.GetAtomWithIdx(c).GetAtomMapNum(), amide_n_map=mol.GetAtomWithIdx(n).GetAtomMapNum(),
        attachment='alpha' if c==mapping[1] else 'gamma')

def reconstruct_parent(mol, mapping):
    rw = Chem.RWMol(mol)
    aa_maps = set(mapping['aa_maps'])
    for i in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomMapNum() in aa_maps], reverse=True): rw.RemoveAtom(i)
    c = map_indices(rw)[mapping['amide_c_map']]
    oxygen = Chem.Atom('O'); oxygen.SetAtomMapNum(10000)
    o = rw.AddAtom(oxygen); rw.AddBond(c, o, Chem.BondType.SINGLE)
    parent = rw.GetMol(); Chem.SanitizeMol(parent)
    return parent

def partition(mol, a_map, b_map):
    """Single heterolysis: C+ side; other side receives precursor H, with explicit balance."""
    explicit = Chem.AddHs(mol)
    for atom in explicit.GetAtoms(): atom.SetNoImplicit(True)
    lookup = map_indices(explicit); a, b = lookup[a_map], lookup[b_map]
    bond = explicit.GetBondBetweenAtoms(a, b)
    assert bond and bond.GetBondType()==Chem.BondType.SINGLE and not bond.IsInRing()
    assert explicit.GetAtomWithIdx(a).GetSymbol()=='C' and explicit.GetAtomWithIdx(b).GetSymbol()=='C'
    rw = Chem.RWMol(explicit); rw.RemoveBond(a, b)
    rw.GetAtomWithIdx(a).SetFormalCharge(1)
    h = Chem.Atom('H'); h.SetNoImplicit(True)
    hidx = rw.AddAtom(h); rw.AddBond(b, hidx, Chem.BondType.SINGLE)
    combined = rw.GetMol(); Chem.SanitizeMol(combined)
    fragments = Chem.GetMolFrags(combined, asMols=True, sanitizeFrags=True)
    assert len(fragments)==2
    ion = next(f for f in fragments if charge(f)==1)
    neutral = next(f for f in fragments if charge(f)==0)
    assert radicals(ion)==radicals(neutral)==0
    ion_v, neutral_v = vector(ion), vector(neutral)
    assert add(ion_v, neutral_v)==add(vector(mol), {'H': 1})
    return dict(formula_vector=ion_v, formula=formula(ion_v), mz=mass(ion_v), charge=1,
        ion_smiles=smiles(ion, mapped=True), neutral_formula_vector=neutral_v,
        neutral_smiles=smiles(neutral, mapped=True), ion_atom_maps=sorted(a.GetAtomMapNum() for a in ion.GetAtoms() if a.GetAtomMapNum()),
        balance_pass=True, radicals=0)

def inventory(case, candidate, reference):
    mol, changed = normalize(candidate['smiles'])
    mapping = glu_mapping(mol)
    parent = reconstruct_parent(mol, mapping)
    reference_mol, reference_changed = normalize(reference['normalized_smiles'])
    assert smiles(parent)==smiles(reference_mol), 'Reconstructed parent graph mismatch'
    assert metric_key(smiles(parent))==case['parent_key']
    assert add(vector(mol), vector(parent), -1)==case['aa_residue']
    generated, grouped = [], {}
    for cut_id, (left, right) in enumerate(zip(mapping['chain_maps'], mapping['chain_maps'][1:])):
        for a, b in [(left, right), (right, left)]:
            q, p = partition(mol, a, b), partition(parent, a, b)
            retained = set(mapping['aa_maps']) <= set(q['ion_atom_maps'])
            absent = not(set(mapping['aa_maps']) & set(q['ion_atom_maps']))
            assert retained or absent
            difference = add(q['formula_vector'], p['formula_vector'], -1)
            assert difference==(case['aa_residue'] if retained else {})
            record = dict(cut_id=cut_id, endpoints=[a, b], retained_aa=retained, query=q, parent=p)
            generated.append(record)
            f = q['formula']
            grouped.setdefault(f, dict(formula=f, formula_vector=q['formula_vector'], mz=q['mz'], charge=1, provenance=[]))
            grouped[f]['provenance'].append(record)
    return dict(key=candidate['key'], source_smiles=candidate['smiles'], normalized_smiles=smiles(mol),
        normalized_mapped_smiles=smiles(mol, mapped=True), tautomer_edits=changed,
        parent_normalized_smiles=smiles(parent), source_parent_smiles=reference['normalized_smiles'],
        reference_tautomer_edits=reference_changed, mapping=mapping, formula=vector(mol), parent_formula=vector(parent),
        generated_partitions=generated, ions=sorted(grouped.values(), key=lambda x:(x['mz'], x['formula'])))

def exclusivity(candidates):
    for index, candidate in enumerate(candidates):
        other = candidates[1-index]
        other_formulas = {x['formula'] for x in other['ions']}
        for ion in candidate['ions']:
            ion['shared_formula'] = ion['formula'] in other_formulas
            ion['other_candidate_window_collision'] = any(abs(ion['mz']-x['mz'])<=2*TOL for x in other['ions'])
            ion['exclusive'] = not ion['shared_formula'] and not ion['other_candidate_window_collision']
    return candidates

def spectrum(row):
    mz, intensity = np.asarray(row['ms2_mzs'], float), np.asarray(row['ms2_normalized_intensities'], float)
    keep = np.isfinite(mz)&np.isfinite(intensity)&(intensity>0)&(mz<float(row['precursor_mz'])-0.5)
    ix = np.flatnonzero(keep)
    return dict(mz=mz[ix], intensity=intensity[ix]/intensity[ix].sum(), raw_intensity=intensity[ix],
        raw_indices=ix, upper=float(row['precursor_mz'])-0.5, adduct=row['adduct'],
        spectrum_id=row.get('spectrum_id'), total_fragment_intensity=float(intensity[ix].sum()), n_fragments=len(ix))

def window_union(masses, upper):
    intervals = sorted((max(0., x-TOL), min(upper, x+TOL)) for x in masses if 0<x<upper)
    merged = []
    for a, b in intervals:
        if not merged or a>merged[-1][1]: merged.append([a, b])
        else: merged[-1][1]=max(merged[-1][1], b)
    return sum(b-a for a,b in merged), merged

def counterpart(ion, channel):
    values = []
    for provenance in ion['provenance']:
        if not provenance['retained_aa']: continue
        v = provenance['parent']['formula_vector']
        if channel=='dehydrated':
            v = add(v, WATER, -1)
            if any(n<0 for n in v.values()): continue
        values.append(dict(mz=mass(v), formula=formula(v), cut_id=provenance['cut_id'],
                           endpoints=provenance['endpoints'], formula_vector=v,
                           algebraic_dehydration_only=(channel=='dehydrated')))
    return values

def assign_options(options, q):
    """Exact small triplet matching: unique ion formula, query peak and parent peak."""
    choices = [(f, sorted(v, key=lambda x:(x['q'], x.get('r', -1), x['cuts']))) for f, v in sorted(options.items())]
    best_score, best_key, best_hits = -1., None, []
    def recurse(pos, used_q, used_r, hits, total):
        nonlocal best_score, best_key, best_hits
        if pos==len(choices):
            key = tuple((h['formula'],h['q'],h.get('r', -1)) for h in hits)
            if total>best_score or (total==best_score and (best_key is None or key<best_key)):
                best_score,best_key,best_hits=total,key,list(hits)
            return
        f, variants = choices[pos]
        recurse(pos+1,used_q,used_r,hits,total)
        for hit in variants:
            qi,ri=hit['q'],hit.get('r')
            qmass=float(q['mz'][qi]); rmass=hit.get('parent_mz')
            if qmass in used_q or (ri is not None and rmass in used_r): continue
            recurse(pos+1,used_q|{qmass},used_r|({rmass} if ri is not None else set()),hits+[dict(formula=f,**hit)],total+float(q['intensity'][qi]))
    recurse(0,set(),set(),[],0.)
    assert 0<=best_score<=1+1e-10
    assert len({h['q'] for h in best_hits})==len(best_hits)
    assert len({float(q['mz'][h['q']]) for h in best_hits})==len(best_hits)
    assert len({h['formula'] for h in best_hits})==len(best_hits)
    parent_hits=[h['r'] for h in best_hits if 'r' in h]
    assert len(set(parent_hits))==len(parent_hits)
    assert len({h['parent_mz'] for h in best_hits if 'r' in h})==len(parent_hits)
    min_cuts = min((len(set(x)) for x in itertools.product(*(h['cuts'] for h in best_hits))), default=0)
    for hit in best_hits:
        hit.update(query_mz=float(q['mz'][hit['q']]),query_relative_fragment_intensity=float(q['intensity'][hit['q']]),
                   query_raw_peak_index=int(q['raw_indices'][hit['q']]))
    return dict(intensity_fraction=best_score,hits=best_hits,n_hits=len(best_hits),min_distinct_cuts=min_cuts,
                two_independent_cut_support=(len(best_hits)>=2 and min_cuts>=2))

def score_arm(candidate,q,parent,offset,channel=None,exclusive=True):
    ions=[i for i in candidate['ions'] if (i['exclusive'] if exclusive else not i['exclusive']) and 0<i['mz']+offset<q['upper']]
    width,windows=window_union([i['mz']+offset for i in ions],q['upper'])
    options={}; counterpart_masses=[]; direct_veto_count=0
    for ion in ions:
        center=ion['mz']+offset
        qmatch=np.flatnonzero(np.abs(q['mz']-center)<=TOL).tolist()
        if channel is None:
            cuts=sorted({p['cut_id'] for p in ion['provenance']})
            options[ion['formula']]=[dict(q=j,cuts=cuts) for j in qmatch]
            continue
        cp=counterpart(ion,channel)
        counterpart_masses.extend(x['mz']+offset for x in cp)
        if np.any(np.abs(parent['mz']-center)<=TOL):
            direct_veto_count+=bool(qmatch)
            continue
        per_pair={}
        for entry in cp:
            rcenter=entry['mz']+offset
            if not 0<rcenter<parent['upper']: continue
            for r in np.flatnonzero(np.abs(parent['mz']-rcenter)<=TOL).tolist():
                for j in qmatch:
                    key=(j,r)
                    per_pair.setdefault(key,dict(q=j,r=r,cuts=[],parent_mz=float(parent['mz'][r]),
                        parent_raw_peak_index=int(parent['raw_indices'][r]),counterpart_annotations=[]))
                    hit=per_pair[key]
                    hit['cuts'].append(entry['cut_id'])
                    hit['counterpart_annotations'].append(dict(**entry,shifted_expected_mz=rcenter))
        for hit in per_pair.values(): hit['cuts']=sorted(set(hit['cuts']))
        options[ion['formula']]=list(per_pair.values())
    assignment=assign_options(options,q)
    # Renaming candidate does not enter the assignment/scoring objective.
    assert all(h['formula'] in {i['formula'] for i in ions} for h in assignment['hits'])
    cpwidth,cpwindows=window_union(counterpart_masses,parent['upper']) if channel is not None else (None,[])
    return dict(**assignment,score=assignment['intensity_fraction']/width if width else 0.,
        n_formula_opportunities=len(ions),n_disjoint_windows=len(windows),window_union_da=width,windows=windows,
        counterpart_unique_masses=len(set(counterpart_masses)),counterpart_union_da=cpwidth,
        counterpart_windows=cpwindows,direct_parent_vetoed_formulas=direct_veto_count,
        parent_available_fragment_peaks=parent['n_fragments'] if channel is not None else None)

def trial(candidates,views,parent,offset,tag):
    channels=['intact'] if parent['adduct']=='[M+H]+' else ['intact','dehydrated']
    assert parent['adduct'] in ('[M+H]+','[M-H2O+H]+')
    output=dict(tag=tag,offset_da=offset,parent_adduct=parent['adduct'],channels=channels,views=[])
    for vi,q in enumerate(views):
        rows=[]
        for candidate in candidates:
            generic=score_arm(candidate,q,parent,offset)
            common=score_arm(candidate,q,parent,offset,exclusive=False)
            joint={channel:score_arm(candidate,q,parent,offset,channel) for channel in channels}
            rows.append(dict(key=candidate['key'],generic=generic,common=common,joint_channels=joint,
                joint_score=float(np.mean([v['score'] for v in joint.values()])),
                joint_intensity_fraction=float(np.mean([v['intensity_fraction'] for v in joint.values()]))))
        output['views'].append(dict(view_index=vi,spectrum_id=q['spectrum_id'],n_query_fragments=q['n_fragments'],
            total_fragment_intensity=q['total_fragment_intensity'],candidates=rows,
            generic_margin=rows[0]['generic']['score']-rows[1]['generic']['score'],
            joint_margin=rows[0]['joint_score']-rows[1]['joint_score']))
    output['aggregated']={}
    for ci,candidate in enumerate(candidates):
        entries=[v['candidates'][ci] for v in output['views']]
        output['aggregated'][candidate['key']]=dict(generic_score=float(np.mean([v['generic']['score'] for v in entries])),
            joint_score=float(np.mean([v['joint_score'] for v in entries])),
            channel_scores={channel:float(np.mean([v['joint_channels'][channel]['score'] for v in entries])) for channel in channels},
            eligible_support=any(j['two_independent_cut_support'] for v in entries for j in v['joint_channels'].values()))
    a,b=[output['aggregated'][c['key']] for c in candidates]
    output['generic_margin']=a['generic_score']-b['generic_score']
    output['joint_margin']=a['joint_score']-b['joint_score']
    output['channel_margins']={channel:a['channel_scores'][channel]-b['channel_scores'][channel] for channel in channels}
    return output

def decision(case,real,shifts,swapped):
    margin=real['joint_margin']; sign=1 if margin>0 else (-1 if margin<0 else 0)
    winner=case['keys'][0] if sign>0 else (case['keys'][1] if sign<0 else None)
    view_margins=[v['joint_margin'] for v in real['views']]
    gates=dict(nonzero_margin=bool(sign),
        exceeds_all_shift_margins=abs(margin)>max(abs(s['joint_margin']) for s in shifts),
        exceeds_swapped_parent_margin=abs(margin)>abs(swapped['joint_margin']),
        independent_cut_support=real['aggregated'][winner]['eligible_support'] if winner else False,
        views_consistent=(sum(v*sign>0 for v in view_margins)>= (2 if case['aa']=='Gly' else 1) and all(v*sign>=0 for v in view_margins)),
        channels_consistent=all(v*sign>=0 for v in real['channel_margins'].values()))
    go=all(gates.values())
    return dict(decision='GO_PROVISIONAL' if go else 'ABSTAIN',unqualified_joint_winner=winner,
        predicted_key=winner if go else None,gates=gates,max_absolute_shift_margin=max(abs(s['joint_margin']) for s in shifts),
        absolute_swapped_margin=abs(swapped['joint_margin']),real_joint_margin=margin,real_generic_margin=real['generic_margin'])

def synthetic_checks():
    """Hand-fixed engine tests, deliberately synthetic masses, not chemical claims."""
    def spec(mz,intensity,adduct='[M+H]+'):
        return spectrum(dict(ms2_mzs=mz,ms2_normalized_intensities=intensity,precursor_mz=301.,adduct=adduct,spectrum_id='synthetic'))
    def ion(name,mz,cut,parent_formula):
        return dict(formula=name,mz=mz,exclusive=True,provenance=[dict(cut_id=cut,endpoints=[cut,cut+1],
            retained_aa=True,parent=dict(formula_vector=parent_formula))])
    q=spec([100.,150.,180.],[0.5,0.3,0.2])
    # These two parent masses are fixed numeric expectations, not calculated through mass().
    p=spec([85.064791329731,99.080441394191],[0.6,0.4])
    wrong=spec([220.,250.],[0.6,0.4])
    candidates=[dict(key='A',ions=[ion('X1',100.,0,{'C':5,'H':9,'O':1}),ion('X2',150.,1,{'C':6,'H':11,'O':1})]),
                dict(key='B',ions=[ion('Y1',110.,0,{'C':5,'H':9,'O':1}),ion('Y2',160.,1,{'C':6,'H':11,'O':1})])]
    real=trial(candidates,[q],p,0.,'synthetic_positive')
    shifts=[trial(candidates,[q],p,o,'synthetic_shift') for o in OFFSETS]
    swap=trial(candidates,[q],wrong,0.,'synthetic_wrong_parent')
    call=decision(dict(keys=['A','B'],aa='Met'),real,shifts,swap)
    assert call['decision']=='GO_PROVISIONAL' and call['predicted_key']=='A'
    hit=real['views'][0]['candidates'][0]['joint_channels']['intact']
    assert abs(hit['intensity_fraction']-0.8)<1e-12 and hit['n_hits']==2 and hit['min_distinct_cuts']==2
    assert abs(hit['score']-20.)<1e-8
    # Two distinct formulas/cuts fit the same observed mass: duplicating its row is not two pieces of evidence.
    overlap=[dict(key='A',ions=[ion('X1',100.,0,{'C':5,'H':9,'O':1}),ion('X2',100.005,1,{'C':6,'H':11,'O':1})]),candidates[1]]
    duplicate_q=spec([100.,100.,180.],[0.25,0.25,0.5])
    dup=trial(overlap,[duplicate_q],p,0.,'synthetic_duplicate')
    duplicate_hit=dup['views'][0]['candidates'][0]['joint_channels']['intact']
    assert duplicate_hit['n_hits']==1 and not duplicate_hit['two_independent_cut_support']
    duplicate_call=decision(dict(keys=['A','B'],aa='Met'),dup,
        [trial(overlap,[duplicate_q],p,o,'synthetic_shift') for o in OFFSETS],
        trial(overlap,[duplicate_q],wrong,0.,'synthetic_wrong_parent'))
    assert duplicate_call['decision']=='ABSTAIN'
    return dict(status='PASS',positive_call=call,positive_intensity_fraction=0.8,positive_score_expected=20.,
        duplicate_call=duplicate_call,duplicate_matched_peaks=duplicate_hit['n_hits'],
        note='Synthetic assignment/gate test, not chemical data or additional scientific experiment.')

def main():
    guard()
    save('SYNTHETIC_TESTS.json',synthetic_checks())
    query_rows=json.loads((SL02/'query_rows.json').read_text(encoding='utf-8'))
    reference_rows=json.loads((SL02/'reference_rows.json').read_text(encoding='utf-8'))
    old_scores=json.loads((SL01/'candidate_scores.json').read_text(encoding='utf-8'))
    sources={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'PROTOCOL.txt',Path(__file__),SL02/'query_rows.json',
        SL02/'reference_rows.json',SL01/'candidate_scores.json',R10/'metric_key.py']}
    manifest=dict(sources_sha256=sources,rdkit_version=RDKIT_VERSION,cases=CASES,offsets_da=OFFSETS,tolerance_da=TOL,
        cpu_affinity_bitmask=AFFINITY,scope='Outcome-selected known retrospective cases; no blind evaluation')
    save('MANIFEST.json',manifest)
    inventories=[]
    for case in CASES:
        ref=reference_rows[str(case['ref_row'])]
        source={c['key']:c for c in old_scores[case['molecule_id']] if c['key'] in case['keys']}
        assert set(source)==set(case['keys'])
        inv=exclusivity([inventory(case,source[k],ref) for k in case['keys']])
        for candidate in inv:
            unique=[x for x in candidate['ions'] if x['exclusive']]
            assert all(abs(a['mz']-b['mz'])>2*TOL for a,b in itertools.combinations(unique,2)), 'Within-candidate exclusive window collision'
        repeat=exclusivity([inventory(case,source[k],ref) for k in reversed(case['keys'])])
        assert {i['key']:i for i in inv}=={i['key']:i for i in repeat}, 'Inventory ordering determinism'
        inventories.append(dict(molecule_id=case['molecule_id'],candidates=inv))
        print('INVENTORY',case['aa'],[(i['key'],len(i['ions']),sum(x['exclusive'] for x in i['ions'])) for i in inv],flush=True)
    inventory_path=save('inventories.json',inventories)
    save('INVENTORY_FREEZE.json',dict(inventory_sha256=sha(inventory_path),manifest_sha256=sha(OUT/'MANIFEST.json'),
        cpu_seconds=time.process_time()-START_CPU,scoring_started=False))
    trials,predictions={},{}
    refs=[spectrum(reference_rows[str(c['ref_row'])]) for c in CASES]
    for ci,(case,inventory_case) in enumerate(zip(CASES,inventories)):
        guard()
        views=[spectrum(q) for q in query_rows if q['molecule_id']==case['molecule_id']]
        assert len(views)==(1 if case['aa']=='Met' else 3)
        assert all(v['adduct']=='[M+H]+' for v in views)
        candidates=inventory_case['candidates']
        real=trial(candidates,views,refs[ci],0.,'real')
        shifts=[]
        for offset in OFFSETS:
            guard(); shifts.append(trial(candidates,views,refs[ci],offset,'mass_shift'))
        swapped=trial(candidates,views,refs[1-ci],0.,'swapped_parent')
        # Candidate-name/order invariance is checked without any truth association.
        reversed_trial=trial(list(reversed(candidates)),views,refs[ci],0.,'order_check')
        assert reversed_trial['aggregated']==real['aggregated']
        assert reversed_trial['joint_margin']==-real['joint_margin']
        assert reversed_trial['generic_margin']==-real['generic_margin']
        trials[case['molecule_id']]=dict(real=real,shifts=shifts,swapped_parent=swapped)
        predictions[case['molecule_id']]=decision(case,real,shifts,swapped)
        print('SCORED',case['aa'],predictions[case['molecule_id']]['decision'],'CPU',round(time.process_time()-START_CPU,3),flush=True)
    trial_path=save('trials.json',trials)
    pred_path=save('predictions.json',predictions)
    freeze=save('PREDICTIONS_FREEZE.json',dict(predictions_sha256=sha(pred_path),trials_sha256=sha(trial_path),
        inventories_sha256=sha(inventory_path),manifest_sha256=sha(OUT/'MANIFEST.json'),
        cpu_seconds=time.process_time()-START_CPU,query_answer_association_read=False,
        caveat='Truth and outcome-selected cases already known historically; freeze is an audit boundary, not blindness.'))
    # Associate already-observed answers only after complete inventory/score/prediction freeze.
    labels={row['molecule_id']:row for row in json.loads((R10/'labels.json').read_text(encoding='utf-8'))}
    label_hash=sha(R10/'labels.json')
    results=[]
    for case in CASES:
        mid=case['molecule_id']; truth=labels[mid]['key']; prediction=predictions[mid]
        assert truth in case['keys']
        results.append(dict(molecule_id=mid,aa=case['aa'],historically_known_truth=truth,
            **prediction,correct_if_called=(prediction['predicted_key']==truth) if prediction['predicted_key'] else None))
    compact=[]
    for mid,items in trials.items():
        for t in [items['real'],*items['shifts'],items['swapped_parent']]:
            for view in t['views']:
                for c in view['candidates']:
                    for arm,score in [('G',c['generic']),('common',c['common']),*[(f'J_{ch}',v) for ch,v in c['joint_channels'].items()]]:
                        compact.append(dict(molecule_id=mid,trial=t['tag'],offset_da=t['offset_da'],parent_adduct=t['parent_adduct'],
                            view_index=view['view_index'],candidate_key=c['key'],arm=arm,score=score['score'],
                            intensity_fraction=score['intensity_fraction'],n_hits=score['n_hits'],min_distinct_cuts=score['min_distinct_cuts'],
                            n_formula_opportunities=score['n_formula_opportunities'],window_union_da=score['window_union_da'],
                            counterpart_union_da=score['counterpart_union_da'],direct_parent_vetoed_formulas=score['direct_parent_vetoed_formulas']))
    with (OUT/'scores_compact.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(compact[0]));writer.writeheader();writer.writerows(compact)
    guard()
    summary=dict(results=results,resources=dict(cpu_seconds=time.process_time()-START_CPU,wall_seconds=time.monotonic()-START_WALL,
        max_observed_rss_mib=MAX_RSS/1024**2,cpu_cores=1,gpu=False,cloud_cost_usd=0),
        validation=dict(status='PASS',distinct_chemistry_partitions=64,tautomer_equivalence=True,parent_graph_isomorphism=True,
            exact_element_charge_balance=True,zero_radicals=True,candidate_order_invariance=True,
            labels_associated_after_prediction_freeze=True,blind_evaluation=False),
        predictions_freeze_sha256=sha(freeze),scores_compact_sha256=sha(OUT/'scores_compact.csv'),
        historical_labels_sha256_read_after_freeze=label_hash,synthetic_tests_sha256=sha(OUT/'SYNTHETIC_TESTS.json'),
        limitation='Exclusivity only within one-cut Glu carbocation inventory; no empirical mechanism or site identification claim.')
    save('summary.json',summary)
    print('COMPLETE',json.dumps(summary['resources']),flush=True)

if __name__=='__main__':
    try: main()
    except Exception as error:
        save('INCOMPLETE.json',dict(error=repr(error),cpu_seconds=time.process_time()-START_CPU,
            wall_seconds=time.monotonic()-START_WALL,max_observed_rss_mib=MAX_RSS/1024**2))
        raise
