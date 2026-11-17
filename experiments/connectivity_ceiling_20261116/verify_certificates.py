"""Independent post-run verification from recorded edge differences; no search rerun."""
import census as C
import collections
import json
import time
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D

def edges(mol,mapping=None):
    result={}
    for bond in mol.GetBonds():
        if bond.GetBeginAtom().GetAtomicNum()<=1 or bond.GetEndAtom().GetAtomicNum()<=1:continue
        a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if mapping is not None:a,b=mapping[a],mapping[b]
        result[(min(a,b),max(a,b),str(bond.GetBondType()))]=bond.GetIsAromatic()
    return result

def exact_smiles(mol):
    mol=Chem.Mol(mol);Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)

def main():
    p=C.OUT
    certificates=json.loads((p/'certificates.json').read_text(encoding='utf-8'))
    census={x['molecule_id']:x for x in json.loads((p/'per_query_census.json').read_text(encoding='utf-8'))}
    seeds=json.loads((p/'seeds.json').read_text(encoding='utf-8'))
    manifest=json.loads((p/'CERTIFICATE_MANIFEST.json').read_text(encoding='utf-8'))
    for field,path in [('protocol_sha256',C.HERE/'PROTOCOL.txt'),('code_sha256',C.HERE/'run.py'),
        ('census_code_sha256',C.HERE/'census.py'),('seeds_sha256',p/'seeds.json'),('phaseA_census_sha256',p/'per_query_census.json'),
        ('phaseA_freeze_sha256',p/'SEEDS_FREEZE.json')]:assert manifest[field]==C.sha(path)
    positive=[];statuses=collections.Counter();unknown=[]
    for case in certificates:
        target=Chem.MolFromSmiles(census[case['molecule_id']]['truth']['normalized_smiles'])
        for row in case['seeds']:
            statuses[row['status']]+=1
            if row['status']=='UNKNOWN':unknown.append((case['molecule_id'],row['rank']))
            if row['status']!='REACHABLE':continue
            C.guard();record=row['certificate'];source=seeds[case['molecule_id']][row['rank']-1]
            seed=Chem.MolFromSmiles(source['normalized_smiles']);mapping=record['target_to_seed_atom_mapping']
            assert len(mapping)==target.GetNumAtoms()==seed.GetNumAtoms() and len(set(mapping))==len(mapping)
            for i,j in enumerate(mapping):
                a,b=target.GetAtomWithIdx(i),seed.GetAtomWithIdx(j)
                assert (a.GetAtomicNum(),a.GetIsotope(),a.GetFormalCharge(),a.GetIsAromatic())==(b.GetAtomicNum(),b.GetIsotope(),b.GetFormalCharge(),b.GetIsAromatic())
            before,after=edges(seed),edges(target,mapping)
            removed={tuple(x) for x in record['actual_deleted_bonds']};added={tuple(x) for x in record['actual_added_bonds']}
            assert set(before)-set(after)==removed and set(after)-set(before)==added
            assert (set(before)-removed)|added==set(after)
            assert 0<len(removed)==len(added)<=2
            assert all(x[2]=='SINGLE' and not before[x] for x in removed)
            assert all(x[2]=='SINGLE' and not after[x] for x in added)
            product=Chem.MolFromSmiles(record['reconstructed_smiles']);assert product is not None
            assert not any(a.GetNumRadicalElectrons() for a in product.GetAtoms())
            assert C.atom_inventory(seed)==C.atom_inventory(target)==C.atom_inventory(product)
            assert D.CalcMolFormula(seed)==D.CalcMolFormula(target)==D.CalcMolFormula(product)
            assert exact_smiles(product)==exact_smiles(target)
            assert C.metric_key(record['reconstructed_smiles'])==case['truth_key']!=row['seed_key']
            positive.append(dict(molecule_id=case['molecule_id'],seed_rank=row['rank'],seed_key=row['seed_key'],
                n_deleted=len(removed),n_added=len(added),new_target=not case['baseline_already_present']))
    summary=json.loads((p/'certificate_summary.json').read_text(encoding='utf-8'))
    assert dict(statuses)==summary['arms']['M']['seed_status_counts']
    assert summary['certificate_sha256']==C.sha(p/'certificates.json')
    assert len({x['molecule_id'] for x in positive if x['new_target']})==summary['arms']['M']['new_covered_out_of_5']
    C.guard()
    result=dict(status='PASS',verification='Recorded edge-set differences, atomic invariants, exact product graph and local metric contract; no reachability search rerun',
        certificate_positions_verified=len(positive),distinct_query_seed_keys=len({(r['molecule_id'],r['seed_key']) for r in positive}),
        new_queries_verified=sorted({r['molecule_id'] for r in positive if r['new_target']}),
        status_counts=dict(statuses),unknown_positions=unknown,positive_certificates=positive,
        certificates_sha256=C.sha(p/'certificates.json'),certificate_summary_sha256=C.sha(p/'certificate_summary.json'),
        resources=dict(cpu_seconds=time.process_time()-C.CPU_START,max_observed_rss_mib=C.MAX_RSS/1024**2))
    C.save('VERIFICATION.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('positive_certificates','unknown_positions')}),flush=True)

if __name__=='__main__':main()
