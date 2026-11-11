"""Prepare frozen R28 reference on the new panel, without reading its answer file."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
sys.path.insert(0,str(HERE.parent/'r29_held_base_smoke/upload'))
from chemistry_runtime import candidate,clean,matches

def main():
    start=time.monotonic();inp=HERE/'inputs';p=dict(np.load(inp/'evaluation.npz'));meta=read(inp/'molecules.json')
    x=np.load(inp/'spectra.npy',mmap_mode='r');off=np.load(inp/'spectrum_offsets.npy')
    mf=[];fr=[];desc=[];weights=[];offsets=[0];pairs=[];cache={};checked=0
    for row,qi in enumerate(p['query']):
        spec=x[off[qi]:off[qi+1]];views={}
        for e in [20,40,60]:
            s=spec[spec[:,2]==e];views[e]=clean(s[:,0],s[:,1],float(s[0,3]))
        for col,ci in enumerate(p['candidates'][row]):
            if ci<0:continue
            if ci not in cache:cache[int(ci)]=candidate(meta[ci]['smiles'])
            f=cache[int(ci)];assert f['supported'];w=[]
            for e in [20,40,60]:
                hit,_=matches(f['mass'],views[e]);w.append(hit/np.sqrt(max(1,len(views[e]))))
                distance=abs(views[e][:,None]-f['mass'][None,:]);near=distance.argmin(1);ok=distance[np.arange(len(near)),near]<=np.maximum(.005,5e-6*np.maximum(views[e],f['mass'][near]))
                dense=np.zeros(len(f['mass']));dense[near[ok]]=1;np.testing.assert_array_equal(hit,dense);checked+=1
            mf.append(f['molecular_fp']);fr.append(f['ion_fp']);desc.append(f['descriptors']);weights.append(np.stack(w,axis=1));offsets.append(offsets[-1]+len(f['mass']));pairs.append([row,col])
    np.savez_compressed(inp/'r28_reference.npz',mol=np.stack(mf),frag=np.concatenate(fr),desc=np.concatenate(desc),weights=np.concatenate(weights),offsets=np.array(offsets),pairs=np.array(pairs))
    report=dict(status='PREPARED_FIXED_REFERENCE',utc=utc(),seconds=time.monotonic()-start,pairs=len(pairs),independent_matches=checked,
        file_sha256=sha(inp/'r28_reference.npz'),models=[r for r in read(R28/'training_result.json')['models'] if r['kind']=='full'],evaluation_labels_read=False)
    for r in report['models']:assert sha(R28/r['path'])==r['sha256']
    save(HERE/'reference_manifest.json',report);print(json.dumps({k:v for k,v in report.items() if k!='models'},indent=2),flush=True)

if __name__=='__main__':main()
