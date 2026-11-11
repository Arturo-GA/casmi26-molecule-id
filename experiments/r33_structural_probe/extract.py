"""Read-only frozen encoders; extract unmasked, two-view mean representations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,torch,traceback,gc
from torch.nn import functional as F
from foundation_model import SpectrumFoundation
from training_io import TrainingData
from control import AcquisitionOnly

def digest_model(model):
    d=hashlib.sha256()
    for k,v in model.state_dict().items():d.update(k.encode());d.update(v.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()

def main():
    assert not (HERE/'extracted.json').exists();output=HERE/'features';assert not output.exists();output.mkdir()
    started=time.monotonic();state('EXTRACTING_FROZEN_FEATURES',active_process=True,pid=os.getpid());disk()
    prepared=read(HERE/'prepared.json');cfg=read(HERE/'config.json')
    for name,digest in prepared['files'].items():assert sha(HERE/name)==digest,name
    for name,digest in prepared['checkpoint_pins'].items():assert sha(R33/name)==digest,name
    for name,digest in prepared['code_pins'].items():assert sha(R32/name)==digest,name
    assert sha(R33/'control.py')==prepared['control_code_sha256']
    torch_settings(torch);data=TrainingData(R32/'data');pairs=np.load(HERE/'inputs/pairs.npy')
    architecture=read(R33/'config.json')['model']
    final=torch.load(R33/'models/best_development.pt',map_location='cpu',weights_only=False)
    initial=torch.load(R33/'models/initial.pt',map_location='cpu',weights_only=False)
    models={}
    for arm,weights in [('pretrained',final['model']),('random',initial['model'])]:
        model=SpectrumFoundation(**architecture);model.load_state_dict(weights);model.eval().requires_grad_(False);models[arm]=model.cuda()
    control=AcquisitionOnly();control.load_state_dict(final['control']);models['acquisition']=control.eval().requires_grad_(False).cuda()
    hashes={arm:digest_model(model) for arm,model in models.items()}
    assert hashes['pretrained']==read(R33/'evaluation/epoch08.json')['model_sha256']
    assert hashes['random']==read(R33/'evaluation/epoch00_initial.json')['model_sha256']
    # Independent CPU/GPU check on a short real pair before the full extraction.
    pick=int(np.argmin(abs(data.lengths[pairs].sum(1)-160)));rows=pairs[pick]
    cb,_=data.batch(rows,device='cpu');gb={k:v.cuda() for k,v in cb.items()};parity={}
    with torch.no_grad():
        for arm,weights in [('pretrained',final['model']),('random',initial['model'])]:
            cpu=SpectrumFoundation(**architecture);cpu.load_state_dict(weights);cpu.eval().requires_grad_(False)
            a=cpu(cb)['representation'];b=models[arm](gb)['representation'].cpu()
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-3);parity[arm]=float((a-b).abs().max());del cpu
    del final,initial,cb,gb;gc.collect();torch.cuda.reset_peak_memory_stats()
    features={arm:np.lib.format.open_memmap(output/f'{arm}.npy',mode='w+',dtype=np.float32,shape=(len(pairs),320)) for arm in cfg['arms']}
    bounds=[0];size=0;blocks=0
    for i,pair in enumerate(pairs):
        need=int(((data.lengths[pair]+127)//128).sum())
        if size and (size==16 or blocks+need>128):bounds.append(i);size=0;blocks=0
        size+=1;blocks+=need
    bounds.append(len(pairs));batches=0
    with torch.no_grad():
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            rows=pairs[lo:hi].reshape(-1);b,_=data.batch(rows,device='cuda',masked=False)
            for arm,model in models.items():
                values=model(b,decode_masked=False)['representation'].reshape(-1,2,320).mean(1)
                assert torch.isfinite(values).all();features[arm][lo:hi]=values.cpu().numpy()
            raw=torch.cat([b['conditions'],F.one_hot(b['adduct'],11).float(),F.one_hot(b['instrument'],5).float()],-1)
            features['raw_acquisition'][lo:hi]=0;features['raw_acquisition'][lo:hi,:22]=raw.reshape(-1,2,22).mean(1).cpu().numpy()
            batches+=1
            if batches%200==0:
                state('EXTRACTING_FROZEN_FEATURES',active_process=True,pid=os.getpid(),identities_done=hi,total_identities=len(pairs),seconds=time.monotonic()-started)
                print('EXTRACTED',hi,'/',len(pairs),'seconds',round(time.monotonic()-started,1),flush=True)
    for value in features.values():value.flush();assert np.isfinite(value).all()
    assert hashes=={arm:digest_model(model) for arm,model in models.items()}
    result=dict(status='FROZEN_FEATURES_EXTRACTED',utc=utc(),seconds=time.monotonic()-started,identities=len(pairs),views=2*len(pairs),
        arms=cfg['arms'],model_hashes_unchanged=True,model_hashes=hashes,cpu_gpu_representation_max_error=parity,
        finite_features=True,no_labels_as_model_input=True,no_masks=True,feature_size=320,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        files={f'features/{arm}.npy':sha(output/f'{arm}.npy') for arm in cfg['arms']},
        code_sha256=sha(Path(__file__)),prepared_sha256=sha(HERE/'prepared.json'),confirmation_access=False,free_disk_gib=disk())
    save(HERE/'extracted.json',result);state('FEATURES_EXTRACTED_PENDING_PROBE',active_process=False,pid=None)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('EXTRACTION_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
