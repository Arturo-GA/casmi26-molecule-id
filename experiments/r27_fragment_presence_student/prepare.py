"""Build candidate-only inputs and training labels; no confirmation spectra."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from chemistry import candidate,clean,matches,DESC
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def main():
    start=time.monotonic();assert not (HERE/'prepared_manifest.json').exists();selection=read(HERE/'selection_manifest.json')
    for n,d in selection['files'].items():assert sha(HERE/n)==d,n
    structures=read(HERE/'inputs/structures.json');keys={s['key']:i for i,s in enumerate(structures)}
    selected=pd.read_parquet(HERE/'inputs/selected_spectral_rows.parquet').set_index('row_id');required=set(selected.index)
    chosen=[];offset=0
    for b in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=32768,columns=['ms2_mzs','ms2_normalized_intensities'],use_threads=False):
        take=[i for i in range(len(b)) if offset+i in required]
        if take:
            values=b.take(pa.array(take)).to_pydict()
            for i,mz,it in zip(take,values['ms2_mzs'],values['ms2_normalized_intensities']):
                info=selected.loc[offset+i];mz=clean(mz,it,float(info.precursor_mz))
                chosen.append(dict(row_id=offset+i,molecule=keys[info.metric_key],energy=int(info.ce_key),mz=mz))
        offset+=len(b)
    assert len(chosen)==len(required)
    chosen.sort(key=lambda r:(r['molecule'],r['energy']));spectrum={(r['molecule'],r['energy']):r for r in chosen}
    assert len(spectrum)==len(chosen)
    view_offsets=[0];masses=[];view_meta=[]
    for r in chosen:
        masses.extend(r['mz']);view_offsets.append(len(masses));view_meta.append(dict(row_id=int(r['row_id']),molecule=r['molecule'],energy=r['energy'],peaks=len(r['mz'])))
    np.savez_compressed(HERE/'inputs/views.npz',mz=np.array(masses,np.float64),offsets=np.array(view_offsets,np.int64))
    save(HERE/'inputs/views.json',view_meta)
    offsets=[0];mol_fp=[];ion_fp=[];desc=[];ions=[];targets=[];coverage=[];summaries=[]
    for i,s in enumerate(structures):
        f=candidate(s['smiles']);assert f['supported'],(i,s['key'],f.get('reason'))
        mol_fp.append(f['molecular_fp']);ion_fp.append(f['ion_fp']);desc.append(f['descriptors']);ions.append(f['mass']);offsets.append(offsets[-1]+len(f['mass']))
        labels=np.full((len(f['mass']),3),255,np.uint8)
        if s['role'] in ('fit','validation'):
            for j,energy in enumerate((20,40,60)):
                q=spectrum[(i,energy)]['mz'];labels[:,j],cov=matches(f['mass'],q)
                coverage.append(dict(molecule=i,role=s['role'],energy=energy,peaks=len(q),coverage=cov,positive_fraction=float(labels[:,j].mean())))
        targets.append(labels);summaries.append(dict(key=s['key'],role=s['role'],theoretical=f['theoretical_ions'],retained=f['retained_ions'],atoms=f['atoms']))
        if (i+1)%500==0:print('STRUCTURES',i+1,'/',len(structures),'ions',offsets[-1],'seconds',round(time.monotonic()-start,1),flush=True)
    arrays=dict(molecule_fp=np.stack(mol_fp),ion_fp=np.concatenate(ion_fp),descriptors=np.concatenate(desc),ion_mass=np.concatenate(ions),offsets=np.array(offsets,np.int64),targets=np.concatenate(targets))
    for name,array in arrays.items():np.save(HERE/'inputs'/f'{name}.npy',array,allow_pickle=False)
    save(HERE/'inputs/structure_coverage.json',summaries);save(HERE/'results/training_target_coverage.json',coverage)
    manifest=dict(status='PREPARED_FOR_PREFLIGHT',utc=utc(),seconds=time.monotonic()-start,summary=selection['summary'],ions=int(offsets[-1]),descriptor_names=DESC,
        shapes={k:list(v.shape) for k,v in arrays.items()},dtypes={k:str(v.dtype) for k,v in arrays.items()},
        files={str(p.relative_to(HERE)).replace('\\','/'):sha(p) for p in (HERE/'inputs').iterdir() if p.is_file()},
        code={n:sha(HERE/n) for n in ['PROTOCOL.txt','common.py','chemistry.py','prepare.py']},
        fragment_generator_sha256=sha(ROOT/'experiments/r21_connected_evidence/graph_fragments.py'),confirmation_spectra_read=False,R21_R22_reserved_labels_read=False)
    save(HERE/'prepared_manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','code')},indent=2),flush=True)
if __name__=='__main__':main()
