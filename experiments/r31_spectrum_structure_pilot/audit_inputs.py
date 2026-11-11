"""Inputs, partition isolation, raw spectral replay, and graph contracts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    begin=time.monotonic();m=read(HERE/'prepared_manifest.json');pins=0
    for name,digest in m['files'].items():assert sha(HERE/'inputs'/name)==digest; pins+=1
    for name,digest in m['code'].items():assert sha(HERE/name)==digest; pins+=1
    molecules=read(HERE/'inputs/molecules.json');qm=read(HERE/'inputs/query_metadata.json')
    role_scaffolds={role:{r['scaffold'] for r in molecules if r['role']==role} for role in ['fit','validation','evaluation']}
    assert all(not role_scaffolds[a]&role_scaffolds[b] for a,b in [('fit','validation'),('fit','evaluation'),('validation','evaluation')])
    for r in molecules:
        assert r['fold'] in [2,3,4]
        if r['role']!='fit':assert not r['r28_scaffold_exposed']
    spectra=np.load(HERE/'inputs/spectra.npy',mmap_mode='r');off=np.load(HERE/'inputs/spectrum_offsets.npy')
    assert np.isfinite(spectra).all() and (spectra[:,0]>0).all() and (spectra[:,1]>0).all()
    assert set(np.unique(spectra[:,2]))=={20.,40.,60.}
    allroles={};hashes={};duplicates=[]
    for role in ['fit','validation','evaluation']:
        p=dict(np.load(HERE/f'inputs/{role}.npz'))
        if role=='evaluation':assert 'gold' not in p and 'molecule' not in p
        for j,q in enumerate(p['query']):
            cs=[int(x) for x in p['candidates'][j] if x>=0];assert 2<=len(cs)<=9 and len(set(cs))==len(cs)
            assert {molecules[i]['role'] for i in cs}=={role}
            assert len({molecules[i]['formula'] for i in cs})==1
            if 'gold' in p:assert cs[int(p['gold'][j])]==p['molecule'][j]
            assert qm[q]['role']==role and int(sum(qm[q]['peaks']))==off[q+1]-off[q]
            allroles[int(q)]=role
            x=spectra[off[q]:off[q+1]];digest=hashlib.sha256(np.round(x[:,:3],6).astype('<f4').tobytes()).hexdigest()
            if digest in hashes and hashes[digest][1]!=role:duplicates.append([hashes[digest],[int(q),role]])
            hashes[digest]=[int(q),role]
    assert not duplicates,'Identical full query spectra across splits: investigate before training'
    atom=np.load(HERE/'inputs/atoms.npy',mmap_mode='r');num=np.load(HERE/'inputs/numbers.npy',mmap_mode='r');bonds=np.load(HERE/'inputs/bonds.npy',mmap_mode='r');mask=np.load(HERE/'inputs/atom_mask.npy',mmap_mode='r');fp=np.load(HERE/'inputs/fingerprints.npy',mmap_mode='r')
    assert np.isfinite(atom).all() and np.array_equal(bonds,bonds.transpose(0,2,1))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    chosen=np.random.default_rng(31007).choice(len(molecules),64,replace=False)
    for i in chosen:
        mol=Chem.MolFromSmiles(molecules[i]['smiles']);n=mol.GetNumAtoms();assert mask[i].sum()==n
        np.testing.assert_array_equal(num[i,:n],[a.GetAtomicNum() for a in mol.GetAtoms()])
        assert np.count_nonzero(bonds[i])==2*mol.GetNumBonds()
        v=np.zeros(1024,np.uint8);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),v);np.testing.assert_array_equal(np.unpackbits(fp[i]),v)
    # Independently read raw rows for 24 query views spread across the three splits.
    qsample=[]
    for role in ['fit','validation','evaluation']:
        qs=sorted([q for q,r in allroles.items() if r==role],key=lambda q:h('audit:'+str(q)))[:8]
        qsample.extend(qs)
    targets={qm[q]['row_ids'][1]:q for q in qsample};found=0;offset=0
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=32768,columns=['ms2_mzs','ms2_normalized_intensities'],use_threads=False):
        indexes=[r-offset for r in targets if offset<=r<offset+len(batch)]
        if indexes:
            d=batch.take(pa.array(indexes)).to_pydict()
            for i,mz,it in zip(indexes,d['ms2_mzs'],d['ms2_normalized_intensities']):
                merged={}
                for mass,intensity in zip(mz,it):
                    if np.isfinite(mass) and np.isfinite(intensity) and mass>0 and intensity>0:merged[mass]=merged.get(mass,0)+intensity
                pairs=sorted(merged.items());peak=np.array([a for a,b in pairs],np.float32);intensity=np.array([b/max(merged.values()) for a,b in pairs],np.float32)
                q=targets[offset+i];x=spectra[off[q]:off[q+1]];x=x[x[:,2]==40]
                np.testing.assert_array_equal(x[:,0],peak);np.testing.assert_allclose(x[:,1],intensity,rtol=1e-6,atol=1e-7);found+=1
        offset+=len(batch)
    assert found==24
    # Build label-free permutation control from fixed metadata, never from model outputs.
    tasks=read(HERE/'inputs/tasks.json');key_query={}
    rowframe=pd.read_parquet(R27/'inputs/eligible_rows.parquet').set_index('row_id')
    for q in qm:key_query[str(rowframe.loc[q['row_ids'][0],'metric_key'])]=q['query_index']
    control={}
    for t in tasks:
        if t['role']!='evaluation':continue
        partner=min(t['rivals'],key=lambda r:h('swap:'+r['key']))['key']
        assert allroles[key_query[partner]]=='evaluation';control[str(key_query[t['key']])]=key_query[partner]
    save(HERE/'permuted_queries.json',control)
    report=dict(status='PASS_INPUT_AUDIT',utc=utc(),seconds=time.monotonic()-begin,pins=pins,graphs_checked=64,raw_spectra_checked=found,
        queries=len(allroles),cross_split_identical_queries=len(duplicates),scaffold_counts={k:len(v) for k,v in role_scaffolds.items()},
        evaluation_labels_read=False,confirmation_reserved_read=False,permutation_sha256=sha(HERE/'permuted_queries.json'))
    save(HERE/'checks/input_audit.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
