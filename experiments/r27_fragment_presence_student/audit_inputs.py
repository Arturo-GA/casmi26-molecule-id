"""Independent label/identity checks before any model is trained."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem
from chemistry import candidate
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def main():
    start=time.monotonic();manifest=read(HERE/'prepared_manifest.json');selection=read(HERE/'selection_manifest.json')
    for p,d in manifest['files'].items():assert sha(HERE/p)==d,p
    for p,d in manifest['code'].items():assert sha(HERE/p)==d,p
    raw_expected=read(ROOT/'research/claude_parallel_r25_validation/EVIDENCIA.json')['sources_local']['data/train.parquet']['sha256']
    assert sha(ROOT/'data/train.parquet')==raw_expected
    s=read(HERE/'inputs/structures.json');dev=read(HERE/'inputs/development.json');reserved=read(HERE/'inputs/confirmation_reserved.json')
    fit={x['key'] for x in s if x['role']=='fit'};val={x['key'] for x in s if x['role']=='validation'};dkeys={x['key'] for x in dev};ckeys={x['key'] for x in reserved}
    assert not fit&val and not (fit|val)&(dkeys|ckeys) and not dkeys&ckeys
    assert {x['fold'] for x in s if x['role'] in ('fit','validation')}<=set([2,3,4])
    assert not {x['scaffold'] for x in s if x['role']=='fit'}&{x['scaffold'] for x in s if x['role']=='validation'}
    f=pd.read_parquet(HERE/'sources/structures.parquet');by=f.drop_duplicates('scorer_key').set_index('scorer_key')
    fit_groups={str(by.loc[k,'identity_group']) for k in fit};assert not fit_groups&{str(by.loc[k,'identity_group']) for k in val|dkeys|ckeys}
    offsets=np.load(HERE/'inputs/offsets.npy');mass=np.load(HERE/'inputs/ion_mass.npy',mmap_mode='r');targets=np.load(HERE/'inputs/targets.npy',mmap_mode='r')
    desc=np.load(HERE/'inputs/descriptors.npy',mmap_mode='r');fp=np.load(HERE/'inputs/ion_fp.npy',mmap_mode='r')
    assert np.isfinite(desc).all() and np.isfinite(mass).all()
    for i,x in enumerate(s):
        a,b=offsets[i:i+2];assert 1<=b-a<=512 and np.all(np.diff(mass[a:b])>0)
        if x['role'] in ('fit','validation'):assert np.all(targets[a:b]<=1)
        else:assert np.all(targets[a:b]==255)
    vm=read(HERE/'inputs/views.json');v=np.load(HERE/'inputs/views.npz');vrows={r['row_id']:i for i,r in enumerate(vm)}
    assert not {s[r['molecule']]['key'] for r in vm}&ckeys
    chosen=sorted([r for r in vm if s[r['molecule']]['role'] in ('fit','validation')],key=lambda r:h('audit:'+str(r['row_id'])))[:96]
    labels_checked=0
    for r in chosen:
        a,b=offsets[r['molecule']:r['molecule']+2];j=vrows[r['row_id']];q=v['mz'][v['offsets'][j]:v['offsets'][j+1]]
        expected=np.zeros(b-a,np.uint8)
        for m in q:
            distance=np.abs(mass[a:b]-m);best=int(np.argmin(distance))
            if distance[best]<=max(.005,5e-6*max(m,mass[a+best])):expected[best]=1
        np.testing.assert_array_equal(expected,targets[a:b,(r['energy']//20)-1]);labels_checked+=len(expected)
    # Recompute graph features from equivalent atom orderings, independently of spectra.
    structural=0
    for i in np.linspace(0,len(s)-1,16,dtype=int):
        m=Chem.MolFromSmiles(s[i]['smiles']);other=Chem.MolToSmiles(m,doRandom=True);out=candidate(other);a,b=offsets[i:i+2]
        np.testing.assert_allclose(out['mass'],mass[a:b],atol=1e-9,rtol=0);np.testing.assert_allclose(out['descriptors'],desc[a:b],atol=1e-6,rtol=0)
        np.testing.assert_array_equal(out['ion_fp'],fp[a:b]);structural+=1
    # Re-read eight raw spectra and reproduce cleaning without the preparation helper.
    want={r['row_id'] for r in chosen[:8]};rowmeta=pd.read_parquet(HERE/'inputs/selected_spectral_rows.parquet').set_index('row_id');offset=0;raw_checked=0
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=32768,columns=['ms2_mzs','ms2_normalized_intensities'],use_threads=False):
        take=[i for i in range(len(batch)) if offset+i in want]
        if take:
            for i,r in zip(take,batch.take(pa.array(take)).to_pylist()):
                rid=offset+i;combined={}
                for mz,it in zip(r['ms2_mzs'],r['ms2_normalized_intensities']):
                    if np.isfinite(mz) and np.isfinite(it) and 10<=mz<float(rowmeta.loc[rid,'precursor_mz'])-1.5 and it>0:combined[mz]=combined.get(mz,0)+it
                threshold=.001*max(combined.values()) if combined else 0
                expected=np.array(sorted(m for m,z in combined.items() if z>=threshold));j=vrows[rid]
                np.testing.assert_array_equal(expected,v['mz'][v['offsets'][j]:v['offsets'][j+1]]);raw_checked+=1
        offset+=len(batch)
    assert raw_checked==8
    cov=read(HERE/'results/training_target_coverage.json');report=dict(status='PASS_INPUT_RELEASE',utc=utc(),seconds=time.monotonic()-start,
        fit_identities=len(fit),validation_identities=len(val),development_queries=len(dkeys),confirmation_metadata_only=len(ckeys),
        source_train_sha256=raw_expected,identity_alias_groups_disjoint=True,internal_scaffold_groups_disjoint=True,
        labels_recomputed=labels_checked,spectra_label_checks=len(chosen),raw_spectra_checks=raw_checked,atom_order_invariance_checks=structural,
        training_peak_coverage=float(np.mean([r['coverage'] for r in cov if r['role']=='fit'])),
        validation_peak_coverage=float(np.mean([r['coverage'] for r in cov if r['role']=='validation'])),
        truncated_structures=sum(r['theoretical']>r['retained'] for r in read(HERE/'inputs/structure_coverage.json')),
        prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),confirmation_spectra_read=False,R21_R22_reserved_labels_read=False)
    save(HERE/'checks/input_audit.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
