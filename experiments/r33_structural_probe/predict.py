"""First development readout predictions, after internal checkpoint selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,torch,traceback,gc
from reader import LinearReader

def main():
    assert not (HERE/'predicted.json').exists();start=time.monotonic();trained=read(HERE/'readers_trained.json');cfg=read(HERE/'config.json')
    assert trained['status']=='READERS_TRAINED_PENDING_DEVELOPMENT_EVALUATION';torch_settings(torch)
    output=HERE/'predictions';assert not output.exists();output.mkdir();split=np.load(HERE/'inputs/split.npy');idx=np.flatnonzero(split==2)
    audit={};files={};state('PREDICTING_DEVELOPMENT',active_process=True,pid=os.getpid())
    for arm in cfg['arms']:
        path=HERE/f'models/{arm}_best.pt';assert sha(path)==trained['arms'][arm]['best_sha256']
        ckpt=torch.load(path,map_location='cpu',weights_only=False);assert ckpt['run_freeze_sha256']==sha(HERE/'RUN_FREEZE.json')
        model=LinearReader(ckpt['mean'],ckpt['std'],ckpt['stats']);model.load_state_dict(ckpt['model']);model.eval()
        features=np.array(np.load(HERE/f'features/{arm}.npy',mmap_mode='r')[idx])
        with torch.no_grad():cpu=model(torch.from_numpy(features[:32]))
        model=model.cuda();logits=[];props=[]
        with torch.no_grad():
            for lo in range(0,len(features),512):
                _,logit,prop=model(torch.tensor(features[lo:lo+512],device='cuda'))
                assert torch.isfinite(logit).all() and torch.isfinite(prop).all();logits.append(logit.cpu().numpy());props.append(prop.cpu().numpy())
        logits=np.concatenate(logits);props=np.concatenate(props)
        np.testing.assert_allclose(logits[:32],cpu[1].numpy(),rtol=3e-5,atol=3e-5)
        np.testing.assert_allclose(props[:32],cpu[2].numpy(),rtol=3e-5,atol=3e-5)
        audit[arm]=dict(selected_epoch=ckpt['epoch'],max_cpu_gpu_fp_error=float(abs(logits[:32]-cpu[1].numpy()).max()),
            max_cpu_gpu_property_error=float(abs(props[:32]-cpu[2].numpy()).max()))
        np.save(output/f'{arm}_logits.npy',logits);np.save(output/f'{arm}_properties.npy',props)
        for kind in ['logits','properties']:files[f'predictions/{arm}_{kind}.npy']=sha(output/f'{arm}_{kind}.npy')
        del model,ckpt;gc.collect();torch.cuda.empty_cache()
    result=dict(status='DEVELOPMENT_PREDICTIONS_READY',utc=utc(),seconds=time.monotonic()-start,identities=len(idx),
        arms=audit,files=files,code_sha256=sha(Path(__file__)),confirmation_access=False)
    save(HERE/'predicted.json',result);state('PREDICTED_PENDING_EVALUATION',active_process=False,pid=None);print(json.dumps(result,indent=2))

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('PREDICTION_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
