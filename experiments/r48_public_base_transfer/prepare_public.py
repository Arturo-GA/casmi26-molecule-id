"""Prepare official public-model features; no query answer access."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
import pandas as pd,pyarrow as pa
from rdkit import RDLogger,rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
R10=e('r10_r8_confirmation_0479_gpu')

def main():
    assert not (HERE/'PUBLIC_PREPARED.json').exists();disk();start=time.monotonic();state('PREPARING_PUBLIC_FEATURES',active_process=True,pid=os.getpid())
    for folder in ('inputs','predictions','evaluation','checks'):(HERE/folder).mkdir(exist_ok=True)
    assert read(HERE/'EXTERNAL_WEIGHTS_READY.json')['query_truth_read'] is False
    public=HERE/'cache/public_bundle';long=HERE/'cache/public0480/ours_bundle';pins=read(HERE/'PUBLIC_MODEL_PINS.json')
    for name,h in pins.items():assert sha(public/name)==h,name
    for name in ('features.py','model.py','config.json'):assert sha(long/name)==sha(public/name)
    assert sha(long/'final_model.pt')=='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
    cfg=read(public/'config.json');assert cfg['external_paths']==[] and rdBase.rdkitVersion=='2026.03.3'
    spec=importlib.util.spec_from_file_location('r48_public_features',public/'features.py');feat=importlib.util.module_from_spec(spec);spec.loader.exec_module(feat)
    external=pd.read_parquet(R10/'output/neural_candidate_features.parquet');external.molecule_id=external.molecule_id.astype(str)
    fixture=pd.read_parquet(HERE/'cache/public0480/neural_public.parquet');fixture.molecule_id=fixture.molecule_id.astype(str)
    keep=fixture.groupby('molecule_id',sort=False).processed.first();fixture=fixture[fixture.molecule_id.isin(keep[keep].index)].copy();assert fixture.molecule_id.nunique()==12
    frames={'external':external,'fixture':fixture}
    raw={'external':pd.read_parquet(R10/'upload/queries.parquet'),'fixture':pd.read_parquet(ROOT/'data/test.parquet')}
    records={};unique=sorted(set(external.smiles.astype(str))|set(fixture.smiles.astype(str)));lookup={s:i for i,s in enumerate(unique)}
    partial=HERE/'inputs/public_candidate_fps.incomplete.npy';assert not partial.exists()
    save(HERE/'inputs/public_candidate_smiles.json',unique)
    packed=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint8,shape=(len(unique),cfg['fp_bits']//8))
    for i,smiles in enumerate(unique):
        packed[i]=np.packbits(feat.structure(smiles,cfg['fp_bits'])[-1])
        if (i+1)%500==0:
            packed.flush();save(HERE/'checks/canonicalization_progress.json',dict(utc=utc(),committed_rows=i+1,total=len(unique),features_sha256=sha(public/'features.py'),smiles_sha256=sha(HERE/'inputs/public_candidate_smiles.json')))
            elapsed=time.monotonic()-start;state('PREPARING_PUBLIC_FEATURES',active_process=True,pid=os.getpid(),structures_done=i+1,structures_total=len(unique),eta_minutes=elapsed/(i+1)*(len(unique)-i-1)/60)
    packed.flush();del packed;os.replace(partial,HERE/'inputs/public_candidate_fps.npy')
    for panel,frame in frames.items():
        q=raw[panel];q.molecule_id=q.molecule_id.astype(str);q=q[q.molecule_id.isin(frame.molecule_id)].sort_values(['molecule_id','spectrum_id']).reset_index(drop=True)
        mids=list(dict.fromkeys(frame.molecule_id.tolist()));ql={mid:i for i,mid in enumerate(mids)};arrays={k:[] for k in ('peaks','lengths','meta','adduct','query','spectrum_ids')};dropped=[]
        for row in q.itertuples(index=False):
            x,n=feat.peaks(row.ms2_mzs,row.ms2_normalized_intensities,row.precursor_mz,cfg['max_peaks'])
            if n<cfg['min_peaks']:dropped.append([str(row.molecule_id),str(row.spectrum_id)]);continue
            metadata,adduct=feat.metadata(row.precursor_mz,row.adduct,row.ionization_mode,row.collision_energy_ev)
            for k,v in [('peaks',x),('lengths',n),('meta',metadata),('adduct',adduct),('query',ql[row.molecule_id]),('spectrum_ids',str(row.spectrum_id))]:arrays[k].append(v)
        arrays={k:np.array(v) for k,v in arrays.items()};assert all(np.bincount(arrays['query'],minlength=len(mids))>0)
        offsets=[0];parts=[]
        for mid in mids:
            g=frame[frame.molecule_id==mid].sort_values('baseline_rank',kind='stable').copy();g['fp_index']=[lookup[s] for s in g.smiles.astype(str)]
            parts.append(g);offsets.append(offsets[-1]+len(g))
        aligned=pd.concat(parts,ignore_index=True);aligned.to_parquet(HERE/f'inputs/{panel}_candidates.parquet',index=False)
        np.savez_compressed(HERE/f'inputs/{panel}_queries.npz',**arrays,query_ids=np.array(mids,dtype=str),candidate_offsets=np.array(offsets),fp_indices=aligned.fp_index.to_numpy(np.int64))
        records[panel]=dict(queries=len(mids),spectra=len(arrays['query']),candidates=len(aligned),dropped_records=dropped)
    from pack_replay_arrays import pack
    pack()
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.ps1'))+[HERE/'NEURAL_TRANSFER_PROTOCOL.txt',HERE/'EXTERNAL_WEIGHT_FREEZE.json',HERE/'EXTERNAL_WEIGHTS_READY.json',HERE/'cache/external_weights.npz',HERE/'PUBLIC_MODEL_PINS.json',HERE/'CPU_GPU_REFERENCE_BRIDGE.json']
    paths+=list((HERE/'inputs').glob('*'))
    paths += [b/name for b in (public,long) for name in ('features.py','model.py','config.json','final_model.pt')]
    paths += [R10/'output/neural_candidate_features.parquet',R10/'upload/queries.parquet',R10/'upload/labels.json',ROOT/'data/test.parquet',HERE/'cache/public0480/neural_public.parquet',HERE/'cache/public0480/neural_ours.parquet',HERE/'sources/ranking.py',HERE/'sources/consensus.py',R46/'panel.py']
    save(HERE/'PUBLIC_RUN_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},query_truth_read=False))
    result=dict(utc=utc(),panels=records,unique_structures=len(unique),seconds=time.monotonic()-start,rdkit_version=rdBase.rdkitVersion,
        query_truth_read=False,sealed_read=False,models={'public':sha(public/'final_model.pt'),'long':sha(long/'final_model.pt')})
    save(HERE/'PUBLIC_PREPARED.json',result);state('READY_FOR_PUBLIC_INFERENCE',active_process=False,pid=None);log('PUBLIC_PREPARED',**result)

if __name__=='__main__':main()
