"""SL05B: target-privileged exact reachability certificates; never a blind generator."""
import census as C
import collections
import hashlib
import itertools
import json
import time
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D

HERE, ROOT, OUT = C.HERE, C.ROOT, C.OUT
MAX_STATES = 4000
MAX_CASE_STATES = 100000
MAX_MAPPINGS = 32
MAX_CPU = 1200

class BudgetStop(Exception):
    pass

def guard():
    info = C.Memory(); info.cb = C.ctypes.sizeof(info)
    assert C.gm(C.handle, C.ctypes.byref(info), info.cb)
    C.MAX_RSS = max(C.MAX_RSS, info.working_set)
    if C.MAX_RSS >= 1900 * 1024**2 or time.process_time() - C.CPU_START >= MAX_CPU:
        raise BudgetStop('Global CPU/memory budget reached; remaining search is UNKNOWN')

def save(name, obj):
    return C.save(name, obj)

def mol_smiles(mol):
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    for atom in copy.GetAtoms(): atom.SetAtomMapNum(0)
    # Keep isomericSmiles=True after removing stereochemistry: isotope labels must remain.
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)

def counter(mol):
    return collections.Counter((a.GetSymbol(), a.GetIsotope(), a.GetFormalCharge()) for a in Chem.AddHs(mol).GetAtoms())

def eligible(mol):
    return [b.GetIdx() for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
            and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1]

def bond_record(mol, bond_index):
    bond = mol.GetBondWithIdx(bond_index)
    return dict(index=bond_index, a=bond.GetBeginAtomIdx(), b=bond.GetEndAtomIdx(), order=str(bond.GetBondType()))

def heavy_edges(mol, mapping=None):
    edges = set()
    for bond in mol.GetBonds():
        if bond.GetBeginAtom().GetAtomicNum() <= 1 or bond.GetEndAtom().GetAtomicNum() <= 1: continue
        a,b = bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if mapping is not None: a,b = mapping[a],mapping[b]
        edges.add((min(a,b),max(a,b),str(bond.GetBondType())))
    return edges

def capped_cut(mol, cuts):
    """Caps are a comparison aid. Charge/isotope inventory plus exactly2k ordinaryH is checked."""
    records = [bond_record(mol, i) for i in cuts]
    rw = Chem.RWMol(mol)
    for item in records:
        rw.RemoveBond(item['a'],item['b'])
        rw.GetAtomWithIdx(item['a']).SetNoImplicit(False)
        rw.GetAtomWithIdx(item['b']).SetNoImplicit(False)
    cut = rw.GetMol()
    try:
        Chem.SanitizeMol(cut)
        if any(a.GetNumRadicalElectrons() for a in cut.GetAtoms()): return None,'nonzero_radicals'
        expected = counter(mol); expected[('H',0,0)] += 2*len(cuts)
        if counter(cut) != expected: return None,'cap_inventory_not_original_plus_2kH'
        if Chem.GetFormalCharge(cut) != Chem.GetFormalCharge(mol): return None,'cap_charge_change'
        return cut,None
    except Exception as error:
        return None,'cap_sanitization:'+type(error).__name__

def atom_properties(atom):
    return (atom.GetAtomicNum(),atom.GetIsotope(),atom.GetFormalCharge(),atom.GetIsAromatic(),
            atom.GetTotalNumHs(includeNeighbors=True),atom.GetNumRadicalElectrons())

def exact_cut_mapping(seed_cut,target_cut,mapping):
    if len(mapping)!=target_cut.GetNumAtoms() or len(set(mapping))!=seed_cut.GetNumAtoms(): return False
    if any(atom_properties(target_cut.GetAtomWithIdx(i))!=atom_properties(seed_cut.GetAtomWithIdx(j)) for i,j in enumerate(mapping)): return False
    if target_cut.GetNumBonds()!=seed_cut.GetNumBonds(): return False
    for bond in target_cut.GetBonds():
        other=seed_cut.GetBondBetweenAtoms(mapping[bond.GetBeginAtomIdx()],mapping[bond.GetEndAtomIdx()])
        if other is None or other.GetBondType()!=bond.GetBondType() or other.GetIsAromatic()!=bond.GetIsAromatic(): return False
    return True

def reconstruct(seed,target,seed_cut,target_cut,seed_cuts,target_cuts,target_key):
    mappings=seed_cut.GetSubstructMatches(target_cut,uniquify=False,useChirality=False,maxMatches=MAX_MAPPINGS)
    errors=[]
    for mapping in mappings:
        if not exact_cut_mapping(seed_cut,target_cut,mapping):
            errors.append('mapping_property_mismatch'); continue
        # Original atom maps survive explicit-H addition/removal and index changes.
        marked=Chem.Mol(seed_cut)
        for atom in marked.GetAtoms(): atom.SetAtomMapNum(atom.GetIdx()+1)
        work=Chem.RWMol(Chem.AddHs(marked))
        additions=[(mapping[target.GetBondWithIdx(i).GetBeginAtomIdx()],mapping[target.GetBondWithIdx(i).GetEndAtomIdx()]) for i in target_cuts]
        needed=collections.Counter(i for edge in additions for i in edge)
        remove=[];failure=None
        for original_index,number in needed.items():
            atom=next(a for a in work.GetAtoms() if a.GetAtomMapNum()==original_index+1)
            ordinary_h=[n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum()==1 and n.GetIsotope()==0 and n.GetFormalCharge()==0]
            if len(ordinary_h)<number: failure='insufficient_ordinary_H_at_new_port'; break
            remove.extend(sorted(ordinary_h)[:number])
        if failure:
            errors.append(failure); continue
        if len(set(remove))!=2*len(target_cuts):
            errors.append('cap_removal_count'); continue
        for index in sorted(remove,reverse=True): work.RemoveAtom(index)
        by_map={a.GetAtomMapNum()-1:a.GetIdx() for a in work.GetAtoms() if a.GetAtomMapNum()}
        for a,b in additions: work.AddBond(by_map[a],by_map[b],Chem.BondType.SINGLE)
        try:
            product=work.GetMol();Chem.SanitizeMol(product)
            product=Chem.RemoveHs(product)
            if any(a.GetNumRadicalElectrons() for a in product.GetAtoms()): raise ValueError('product_radicals')
            if counter(product)!=counter(seed) or counter(product)!=counter(target): raise ValueError('product_inventory')
            if Chem.GetFormalCharge(product)!=Chem.GetFormalCharge(target): raise ValueError('product_charge')
            if D.CalcMolFormula(product)!=D.CalcMolFormula(target): raise ValueError('product_formula')
            product_smiles=mol_smiles(product)
            if product_smiles!=mol_smiles(target): raise ValueError('product_exact_graph')
            if C.metric_key(product_smiles)!=target_key: raise ValueError('product_metric_key')
            old_edges=heavy_edges(seed);new_edges=heavy_edges(target,mapping)
            deleted=sorted(old_edges-new_edges);added=sorted(new_edges-old_edges)
            if not (0<len(deleted)==len(added)<=len(seed_cuts)): raise ValueError('actual_edit_count')
            if not all(e[2]=='SINGLE' for e in deleted+added): raise ValueError('non_single_edit')
            return dict(seed_cut_bonds=[bond_record(seed,i) for i in seed_cuts],
                target_cut_bonds=[bond_record(target,i) for i in target_cuts],
                target_to_seed_atom_mapping=list(mapping),seed_cut_graph=mol_smiles(seed_cut),target_cut_graph=mol_smiles(target_cut),
                reconstructed_smiles=product_smiles,reconstructed_key=target_key,
                actual_deleted_bonds=deleted,actual_added_bonds=added,n_deleted=len(deleted),n_added=len(added),
                caps_added=2*len(seed_cuts),ordinary_H_removed=2*len(target_cuts),
                inventory_formula_charge_radicals_exact_graph_checks='PASS',mappings_examined=len(errors)+1),None
        except Exception as error:
            errors.append(str(error))
    return None,dict(reason='no_verified_reconstruction',mapping_count=len(mappings),mapping_limit_reached=len(mappings)>=MAX_MAPPINGS,errors=errors[:8])

def build_target_index(target):
    bonds=eligible(target);lookup={1:{},2:{}};stats={};used=0
    for depth in (1,2):
        total=len(bonds) if depth==1 else len(bonds)*(len(bonds)-1)//2
        attempted=0;failures=collections.Counter()
        for cuts in itertools.combinations(bonds,depth):
            guard()
            if used>=MAX_STATES: break
            used+=1;attempted+=1;cut,error=capped_cut(target,cuts)
            if error: failures[error]+=1; continue
            lookup[depth].setdefault(mol_smiles(cut),tuple(cuts))
        stats[depth]=dict(possible=total,attempted=attempted,invalid_states=dict(failures),
            unique_graphs=len(lookup[depth]),complete=(attempted==total and not failures))
    return lookup,stats

def search_seed(seed,target,target_key,lookup,target_stats,case_remaining):
    bonds=eligible(seed);seen=0;depth_stats={};validation_failures=[]
    for depth in (1,2):
        possible=len(bonds) if depth==1 else len(bonds)*(len(bonds)-1)//2
        attempted=0;failures=collections.Counter();signature_matches=0
        for cuts in itertools.combinations(bonds,depth):
            guard()
            if seen>=MAX_STATES or seen>=case_remaining: break
            seen+=1;attempted+=1;cut,error=capped_cut(seed,cuts)
            if error: failures[error]+=1; continue
            counterpart=lookup[depth].get(mol_smiles(cut))
            if counterpart is None: continue
            signature_matches+=1;target_cut,error=capped_cut(target,counterpart)
            assert error is None
            certificate,error=reconstruct(seed,target,cut,target_cut,cuts,counterpart,target_key)
            if certificate:
                depth_stats[depth]=dict(possible=possible,attempted=attempted,invalid_states=dict(failures),
                    signature_matches=signature_matches,stopped_after_positive=True)
                return dict(status='REACHABLE',certificate=certificate,search_depth=depth,states_examined=seen,
                    depth_stats=depth_stats,validation_failures=validation_failures)
            validation_failures.append(dict(depth=depth,seed_cuts=list(cuts),target_cuts=list(counterpart),**error))
        depth_stats[depth]=dict(possible=possible,attempted=attempted,invalid_states=dict(failures),signature_matches=signature_matches,
            complete=(attempted==possible and not failures))
    complete=all(x.get('complete',False) for x in depth_stats.values()) and all(x['complete'] for x in target_stats.values()) and not validation_failures
    return dict(status='OUTSIDE_UP_TO_2' if complete else 'UNKNOWN',states_examined=seen,depth_stats=depth_stats,validation_failures=validation_failures)

def synthetic_tests():
    examples=[('one_reconnection','Cc1ccccc1O','Cc1ccc(O)cc1',1),
        ('two_reconnections_isotope_labels','[12CH3][13CH]([19F])[14CH]([35Cl])[15CH2][16CH3]',
         '[12CH3][13CH2][14CH2][15CH]([19F])[16CH2][35Cl]',2)]
    tests=[]
    for name,seed_text,target_text,expected in examples:
        sd,td=C.describe(seed_text),C.describe(target_text)
        seed,target=Chem.MolFromSmiles(sd['normalized_smiles']),Chem.MolFromSmiles(td['normalized_smiles'])
        assert counter(seed)==counter(target) and sd['key']!=td['key']
        index,stats=build_target_index(target)
        result=search_seed(seed,target,td['key'],index,stats,MAX_CASE_STATES)
        assert result['status']=='REACHABLE' and result['certificate']['n_deleted']==expected and result['certificate']['n_added']==expected
        tests.append(dict(name=name,seed=seed_text,target=target_text,expected_edits=expected,**result))
    # A formula equality alone is not the graph identity test used by the certificate.
    assert C.describe('CCO')['formula']==C.describe('COC')['formula']
    assert mol_smiles(Chem.MolFromSmiles('CCO'))!=mol_smiles(Chem.MolFromSmiles('COC'))
    assert counter(Chem.MolFromSmiles('CCO'))!=counter(Chem.MolFromSmiles('CCCO'))
    assert C.metric_key('Cc1ccccc1O')==C.metric_key('Oc1ccccc1C')
    return dict(status='PASS',positive_tests=tests,formula_alone_not_certificate=True,
        incompatible_composition_checked=True,same_identity_is_zero_edit=True,
        caveat='Isotope-labelled two-edit example is a software test, not an experimental molecule or chemical mechanism claim.')

def main():
    guard();save('CERTIFICATE_TESTS.json',synthetic_tests())
    seeds=json.loads((OUT/'seeds.json').read_text(encoding='utf-8'))
    census=json.loads((OUT/'per_query_census.json').read_text(encoding='utf-8'))
    freeze=json.loads((OUT/'SEEDS_FREEZE.json').read_text(encoding='utf-8'))
    assert freeze['seeds_sha256']==C.sha(OUT/'seeds.json')
    manifest=dict(protocol_sha256=C.sha(HERE/'PROTOCOL.txt'),code_sha256=C.sha(__file__),census_code_sha256=C.sha(HERE/'census.py'),
        seeds_sha256=C.sha(OUT/'seeds.json'),phaseA_census_sha256=C.sha(OUT/'per_query_census.json'),
        phaseA_freeze_sha256=C.sha(OUT/'SEEDS_FREEZE.json'),max_states_per_seed_and_target=MAX_STATES,
        max_case_seed_states=MAX_CASE_STATES,max_mappings=MAX_MAPPINGS,max_cpu_seconds=MAX_CPU,
        privileged_information='Target structures known from phaseA; this is a reachability oracle, not blind generation.')
    save('CERTIFICATE_MANIFEST.json',manifest)
    results=[];budget_exhausted=False
    for case in census:
        mid=case['molecule_id'];target_data=case['truth'];target=Chem.MolFromSmiles(target_data['normalized_smiles'])
        rows=[];target_stats=None;lookup=None;states_used=0
        for source in seeds[mid]:
            base=dict(rank=source['rank'],seed_key=source.get('key'),seed_smiles=source.get('normalized_smiles'))
            if not source['valid']:
                rows.append(dict(**base,status='UNKNOWN',reason='invalid_seed',states_examined=0));continue
            if source['key']==target_data['key']:
                rows.append(dict(**base,status='ALREADY_PRESENT_0_EDITS',states_examined=0));continue
            if source['atom_inventory']!=target_data['atom_inventory']:
                rows.append(dict(**base,status='IMPOSSIBLE_COMPOSITION',states_examined=0));continue
            if budget_exhausted:
                rows.append(dict(**base,status='UNKNOWN',reason='global_budget',states_examined=0));continue
            try:
                guard()
                if lookup is None:lookup,target_stats=build_target_index(target)
                seed=Chem.MolFromSmiles(source['normalized_smiles'])
                result=search_seed(seed,target,target_data['key'],lookup,target_stats,MAX_CASE_STATES-states_used)
                states_used+=result['states_examined'];rows.append(dict(**base,**result))
            except BudgetStop:
                budget_exhausted=True;rows.append(dict(**base,status='UNKNOWN',reason='global_budget',states_examined=None))
        allowed=dict(M={r['rank'] for r in seeds[mid]},I=set(case['inferred_arm_seed_ranks']),O=set(case['oracle_arm_seed_ranks']))
        arms={}
        for arm,ranks in allowed.items():
            rr=[r for r in rows if r['rank'] in ranks]
            arms[arm]=dict(selected_seed_positions=len(rr),already_present=any(r['status']=='ALREADY_PRESENT_0_EDITS' for r in rr),
                reachable_from_other_seed=any(r['status']=='REACHABLE' for r in rr),
                unknown=any(r['status']=='UNKNOWN' for r in rr),
                new_coverage=(not case['zero_edit_truth_ranks'] and any(r['status']=='REACHABLE' for r in rr)),
                status_counts=dict(collections.Counter(r['status'] for r in rr)),
                reachable_seed_ranks=[r['rank'] for r in rr if r['status']=='REACHABLE'])
        results.append(dict(molecule_id=mid,truth_key=target_data['key'],truth_formula=target_data['formula'],
            baseline_already_present=bool(case['zero_edit_truth_ranks']),inferred_formula=case['inferred_formula'],
            target_search=target_stats,seed_states_examined=states_used,arms=arms,seeds=rows))
        save('certificate_checkpoint.json',results)
        print('CASE',mid,'newM',arms['M']['new_coverage'],'reachable',len(arms['M']['reachable_seed_ranks']),
              'unknown',arms['M']['status_counts'].get('UNKNOWN',0),'CPU',round(time.process_time()-C.CPU_START,3),flush=True)
    path=save('certificates.json',results)
    phaseA=json.loads((OUT/'census_summary.json').read_text(encoding='utf-8'))
    summary=dict(n_queries=11,baseline_already_present=sum(r['baseline_already_present'] for r in results),baseline_absent=5,
        arms={a:dict(new_covered_out_of_5=sum(r['arms'][a]['new_coverage'] for r in results),
             queries_reachable_from_other_seed=sum(r['arms'][a]['reachable_from_other_seed'] for r in results),
             queries_with_unknown=sum(r['arms'][a]['unknown'] for r in results),
             seed_status_counts=dict(collections.Counter(s['status'] for r in results for s in r['seeds'] if s['rank'] in
                 (set(range(1,26)) if a=='M' else set(next(c for c in census if c['molecule_id']==r['molecule_id'])['inferred_arm_seed_ranks' if a=='I' else 'oracle_arm_seed_ranks']))))) for a in ['M','I','O']},
        budget_exhausted=budget_exhausted,certificate_sha256=C.sha(path),
        decision='GO_SMALL_BLIND_PILOT_ONLY' if sum(r['arms']['M']['new_coverage'] for r in results)>=2 else 'NO_GO_WIDE_GENERATION_FROM_THIS_CEILING',
        resources=dict(cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.WALL_START,
            max_observed_rss_mib=C.MAX_RSS/1024**2,phaseA_cpu_seconds=phaseA['resources']['cpu_seconds'],
            e08_total_cpu_seconds=phaseA['resources']['cpu_seconds']+time.process_time()-C.CPU_START,cpu_cores=1,gpu=False,cloud_cost_usd=0),
        limits=['Target-privileged reachability, not inference or ranking','Same historical25 seed positions per query; not B*',
            'Only up to2 single-heavy-bond reconnections; charge/isotope composition preserved','UNKNOWN is not a negative result'])
    save('certificate_summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        save('CERTIFICATE_INCOMPLETE.json',dict(error=repr(error),cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.WALL_START));raise
