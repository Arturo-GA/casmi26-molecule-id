"""Independent source and partition audit of R32 artifacts; no confirmation outcomes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
sys.path.insert(0,str(ROOT));from tools.metric_key import metric_key
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    started=time.monotonic();result_path=HERE/'checks/input_audit.json';assert not result_path.exists()
    manifest=read(HERE/'prepared_manifest.json');pins=0
    for name,digest in manifest['files'].items():assert sha(HERE/name)==digest,name;pins+=1
    for name,digest in manifest['code'].items():assert sha(HERE/name)==digest,name;pins+=1
    assert sha(HERE/'checks/protected_spectral_hashes.npy')==manifest['protected_hashes_sha256'];pins+=1
    ids=pd.read_parquet(HERE/'data/training_identities.parquet');meta=pd.read_parquet(HERE/'data/packed_metadata.parquet')
    original=pd.read_parquet(ROOT/'experiments/r27_fragment_presence_student/sources/structures.parquet')
    npgroups=set(original.loc[original.libs.astype(str).str.contains('enveda-np-examples'),'identity_group'].astype(str))
    assert not set(ids.identity_group.astype(str))&npgroups
    assert not ids.fold.isin([0,1]).any();assert set(ids.role)<=set(['fit','development'])
    for column in ['key','identity_group','scaffold_group']:
        assert not set(ids.loc[ids.role=='fit',column])&set(ids.loc[ids.role=='development',column]),column
    for col in ['key','identity_group']:
        assert ids.groupby(col).role.nunique().max()==1
    arrays={n:np.load(HERE/f'data/{n}.npy',mmap_mode='r') for n in ['spectra','offsets','conditions','adduct','instrument','molecule','role','row_id','fingerprints_train','properties_train']}
    assert np.array_equal(arrays['row_id'],meta.row_id)
    assert np.array_equal(ids.molecule_index.to_numpy()[arrays['molecule']],meta.molecule_index.to_numpy())
    assert np.array_equal(arrays['role'],meta.role)
    assert np.array_equal(np.diff(arrays['offsets']),meta.peaks)
    assert arrays['offsets'][0]==0 and arrays['offsets'][-1]==len(arrays['spectra'])
    assert arrays['conditions'].shape==(len(meta),6) and np.isfinite(arrays['conditions']).all()
    assert np.isfinite(arrays['spectra']).all() and (arrays['spectra']>0).all()
    protected=set(np.load(HERE/'checks/protected_spectral_hashes.npy').astype(str))
    assert not set(meta.signature)&protected
    assert meta.groupby('signature').molecule_index.nunique().max()==1
    assert meta.groupby('signature').role.nunique().max()==1
    stats=read(HERE/'data/fit_statistics.json');fitids=np.flatnonzero(ids.role.to_numpy()=='fit')
    target=np.log1p(arrays['properties_train'][fitids]);np.testing.assert_allclose(target.mean(0),stats['property_mean'],rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(np.maximum(target.std(0),.05),stats['property_std'],rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(np.unpackbits(arrays['fingerprints_train'][fitids],axis=1).mean(0),stats['fingerprint_frequency'],atol=1e-12)
    # Verify representative labels against metric canonicalization and independently rebuilt fingerprints.
    picks=sorted(range(len(ids)),key=lambda i:h('audit_structure:'+str(ids.iloc[i]['key'])))[:128]
    for symbol in ['5','14','15','34','53']:
        rare=ids.index[ids.elements.str.split(',').map(lambda zs:symbol in zs)].tolist()
        picks+=sorted(rare,key=lambda i:h('audit_rare:'+str(ids.iloc[i]['key'])))[:8]
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    for i in sorted(set(picks)):
        r=ids.iloc[i];assert metric_key(r.smiles)==r.key,'Metric key mismatch'
        mol=Chem.MolFromSmiles(r.smiles);Chem.RemoveStereochemistry(mol);bits=np.zeros(4096,np.uint8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),bits)
        assert np.array_equal(np.packbits(bits),arrays['fingerprints_train'][i])
        expected=[sum(a.GetAtomicNum()==z for a in mol.GetAtoms()) for z in read(HERE/'target_contract.json')['elements']]
        np.testing.assert_allclose(expected,arrays['properties_train'][i,:12],atol=0,rtol=0)
    # Check both splits and every supported adduct directly against original spectral rows.
    sample=set()
    for role in [0,1]:
        choices=meta.index[meta.role==role].tolist();sample.update(sorted(choices,key=lambda i:h('raw_audit:'+str(meta.iloc[i].row_id)))[:24])
    for ad in sorted(meta.adduct.unique()):
        choices=meta.index[meta.adduct==ad].tolist();sample.add(min(choices,key=lambda i:h('raw_adduct:'+str(meta.iloc[i].row_id))))
    sample.add(int(meta.peaks.argmax()));byrow={int(meta.iloc[i].row_id):i for i in sample};remaining=set(byrow)
    offset=0;checked=0
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=16384,columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct'],use_threads=False):
        wanted=[rid for rid in remaining if offset<=rid<offset+len(batch)]
        if wanted:
            d=batch.take(pa.array([r-offset for r in wanted])).to_pydict()
            for j,rid in enumerate(wanted):
                i=byrow[rid];pairs=[(float(x),float(y)) for x,y in zip(d['ms2_mzs'][j],d['ms2_normalized_intensities'][j]) if np.isfinite(x) and np.isfinite(y) and x>0 and y>0]
                merged={}
                for mass,intensity in pairs:merged[mass]=merged.get(mass,0.)+intensity
                ymax=max(merged.values());expected=np.array([(mass,merged[mass]/ymax) for mass in sorted(merged)],np.float32)
                actual=arrays['spectra'][arrays['offsets'][i]:arrays['offsets'][i+1]]
                np.testing.assert_allclose(actual,expected,rtol=2e-7,atol=1e-7)
                assert abs(arrays['conditions'][i,0]*1500-d['precursor_mz'][j])<1e-3
                assert read(HERE/'target_contract.json')['adducts'][int(arrays['adduct'][i])]==d['adduct'][j]
                checked+=1;remaining.remove(rid)
        offset+=len(batch)
        if not remaining:break
    assert checked==len(sample)
    result=dict(status='PASS_INPUT_AUDIT',utc=utc(),seconds=time.monotonic()-started,hash_pins=pins,
        structures_rebuilt=len(set(picks)),raw_spectra_rebuilt=checked,all_records_checked=len(meta),
        train_development_identity_scaffold_disjoint=True,np_alias_overlap=0,identity_fold01_overlap=0,
        protected_hash_overlap=0,fit_statistics_reproduced=True,confirmation_answers_read=False,
        code_sha256=sha(Path(__file__)),prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'))
    save(result_path,result);state('INPUT_AUDIT_PASSED',active_process=False);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
