"""Frozen R34 inference on observed R10 inputs. No query answer access."""
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(R32))
from foundation_model import SpectrumFoundation,make_blocks

class Acquisition(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(22,320),nn.GELU(),nn.Linear(320,320),nn.GELU(),nn.LayerNorm(320))
        self.fingerprint=nn.Sequential(nn.Linear(320,640),nn.GELU(),nn.Linear(640,4096))
        self.properties=nn.Sequential(nn.Linear(320,320),nn.GELU(),nn.Linear(320,105))
    def forward(self,b,decode_masked=False):
        x=torch.cat([b['conditions'],F.one_hot(b['adduct'],11).float(),F.one_hot(b['instrument'],5).float()],-1)
        x=self.net(x)
        return dict(fingerprint_logits=self.fingerprint(x),property_values=self.properties(x))

def settings():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)

def batch(arrays,rows,device):
    offsets=arrays['offsets']
    spectra=[arrays['spectra'][offsets[i]:offsets[i+1]] for i in rows]
    return make_blocks(spectra,arrays['conditions'][rows],arrays['adduct'][rows],arrays['instrument'][rows],device=device)

def model(arm):
    cfg=read(R34/'config.json')
    net=Acquisition() if arm=='acquisition' else SpectrumFoundation(**cfg['model'])
    checkpoint=R34/f'models/{arm}_best_internal.pt'
    audit=read(R34/'checks/completed_checkpoint_replay.json')['arms'][arm]
    assert sha(checkpoint)==audit['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['epoch']==audit['best_epoch']
    net.load_state_dict(saved['model']);net.eval().requires_grad_(False)
    h=hashlib.sha256()
    for name,value in net.state_dict().items():h.update(name.encode());h.update(value.cpu().contiguous().numpy().tobytes())
    assert h.hexdigest()==audit['model_digest']
    return net

def corrected(out,stats):
    raw=out['fingerprint_logits']
    weight=torch.tensor(stats['positive_weight'],device=raw.device,dtype=raw.dtype)
    frequency=torch.tensor(stats['fp_frequency'],device=raw.device,dtype=raw.dtype)
    active=torch.tensor(stats['fp_active'],device=raw.device)
    return torch.where(active,raw,torch.logit(frequency)+weight.log())-weight.log()

@torch.inference_mode()
def smoke():
    assert not (HERE/'checks/smoke.json').exists();settings();start=time.monotonic()
    arrays=load_npz(HERE/'inputs/spectra.npz');ids=read(HERE/'inputs/query_ids.json')
    selected=sorted(range(len(ids)),key=lambda i:hashlib.sha256(('R37-smoke|'+ids[i]).encode()).hexdigest())[:12]
    rows=np.flatnonzero(np.isin(arrays['query'],selected));stats=read(R34/'inputs/target_statistics.json');reports={}
    for arm in ('pretrained','scratch','acquisition'):
        net=model(arm);cpu=corrected(net(batch(arrays,rows,'cpu')),stats).numpy()
        net=net.cuda();torch.cuda.synchronize();begin=time.monotonic()
        gpu=corrected(net(batch(arrays,rows,'cuda')),stats).cpu().numpy()
        torch.cuda.synchronize();seconds=time.monotonic()-begin
        absolute=float(abs(cpu-gpu).max());prob=float(abs(1/(1+np.exp(-np.clip(cpu,-60,60)))-1/(1+np.exp(-np.clip(gpu,-60,60)))).max())
        # R34 already documented FP32 CPU/GPU backend drift; predeclared smoke
        # bound is on both logits and probabilities, without using outcomes.
        assert absolute<.01 and prob<.0005,(arm,absolute,prob)
        replay=[]
        for row in rows[:4]:replay.append(corrected(net(batch(arrays,np.array([row]),'cuda')),stats).cpu().numpy()[0])
        np.testing.assert_allclose(np.stack(replay),gpu[:4],rtol=1e-4,atol=.002)
        reports[arm]=dict(spectra=len(rows),seconds=seconds,cpu_gpu_max_logit_error=absolute,cpu_gpu_max_probability_error=prob,
                          gpu_replays=4,projected_inference_seconds=seconds*875/len(rows))
        del net
        torch.cuda.empty_cache()
    result=dict(status='PASS_SMOKE_WITHOUT_LABELS',utc=utc(),seconds=time.monotonic()-start,queries=12,spectra=len(rows),
                arms=reports,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,source=sha(HERE/'inputs/spectra.npz'),
                cpu_tolerance_predeclared=dict(logit=.01,probability=.0005),script_sha256=sha(__file__),cpu_threads=torch.get_num_threads())
    save(HERE/'checks/smoke.json',result);log('SMOKE_PASS',**result)

@torch.inference_mode()
def run():
    assert not (HERE/'prediction_freeze.json').exists();settings();start=time.monotonic()
    assert read(HERE/'checks/smoke.json')['status']=='PASS_SMOKE_WITHOUT_LABELS'
    arrays=load_npz(HERE/'inputs/spectra.npz');ids=read(HERE/'inputs/query_ids.json');stats=read(R34/'inputs/target_statistics.json')
    report={};files={};counts=np.bincount(arrays['query'],minlength=len(ids))
    for arm in ('pretrained','scratch','acquisition'):
        net=model(arm).cuda();sums=np.zeros((len(ids),4096),np.float64);spectral=np.empty((len(arrays['query']),4096),np.float32)
        for lo in range(0,len(spectral),16):
            rows=np.arange(lo,min(lo+16,len(spectral)))
            output=corrected(net(batch(arrays,rows,'cuda')),stats).cpu().numpy();assert np.isfinite(output).all()
            spectral[rows]=output;np.add.at(sums,arrays['query'][rows],output.astype(float))
        averaged=(sums/counts[:,None]).astype(np.float32)
        np.save(HERE/f'predictions/{arm}_spectral_logits.npy',spectral)
        np.save(HERE/f'predictions/{arm}_query_logits.npy',averaged)
        for kind in ('spectral','query'):
            name=f'{arm}_{kind}_logits.npy';files[name]=sha(HERE/'predictions'/name)
        report[arm]=dict(checkpoint_sha256=sha(R34/f'models/{arm}_best_internal.pt'),seconds_since_start=time.monotonic()-start)
        log('INFERENCE_ARM_COMPLETE',arm=arm,seconds=time.monotonic()-start)
        del net
        torch.cuda.empty_cache()
    result=dict(status='PREDICTIONS_FROZEN_WITHOUT_QUERY_LABELS',utc=utc(),seconds=time.monotonic()-start,
        files=files,models=report,queries=len(ids),spectra=len(arrays['query']),mean_over_all_observed_spectra=True,
        collision_energy_unknown=True,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        prepared_sha256=sha(HERE/'prepared.json'),freeze_sha256=sha(HERE/'RUN_FREEZE.json'),query_labels_read=False,model_updates=0)
    save(HERE/'prediction_freeze.json',result);log('INFERENCE_FROZEN',seconds=result['seconds'],gpu_gib=result['peak_gpu_gib'])

if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:run()
