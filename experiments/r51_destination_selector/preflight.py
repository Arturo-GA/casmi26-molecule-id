import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

def main():
    assert not (HERE/'PREFLIGHT.json').exists();settings();fit=Fit();A=Panel('A');checks={};initial={}
    for arm in ARMS:
        torch.manual_seed(510);net=Gate(arm).cuda();w=A.weights(net);np.testing.assert_allclose(w,A.uniform,rtol=0,atol=3e-8);np.testing.assert_allclose(A.metrics(w),A.baseline,rtol=0,atol=1e-12)
        b=fit.batch(np.arange(12),510,drop=False);net.eval();permutation=torch.tensor([5,1,3,0,2,4],device='cuda');out=net(b['features'],b['valid']);perm=net(b['features'][:,permutation],b['valid'][:,permutation]);error=float(abs(perm-out[:,permutation]).max());assert error<1e-6
        cpu=copy.deepcopy(net).cpu();cpu.eval()
        with torch.no_grad():replay=cpu(b['features'].cpu(),b['valid'].cpu()).numpy()
        np.testing.assert_allclose(replay,out.detach().cpu().numpy(),atol=1e-6,rtol=0);checks[arm]=dict(parameters=sum(p.numel() for p in net.parameters()),permutation_error=error)
        initial[arm]=float(fit.loss(out,b,arm).detach());del net,cpu
    assert abs(initial['public_context']-initial['metadata_public'])<1e-6 and abs(initial['public_context']-initial['shuffled_public'])<1e-6
    torch.manual_seed(999);net=Gate('public_context').cuda();opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=0);b=fit.batch(np.arange(32),999,drop=False);net.eval();before=float(fit.loss(net(b['features'],b['valid']),b,'public_context').detach());gradient=None
    for step in range(30):
        opt.zero_grad(set_to_none=True);loss=fit.loss(net(b['features'],b['valid']),b,'public_context');loss.backward();gradient=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True));opt.step()
    after=float(fit.loss(net(b['features'],b['valid']),b,'public_context').detach());assert after<before and gradient>0,(before,after,gradient)
    result=dict(utc=utc(),status='PREFLIGHT_PASS',checks=checks,initial_losses=initial,fit_only_learning_smoke=dict(before=before,after=after,steps=30,weights_discarded=True),A_uniform=summary(A.baseline),cpu_threads=torch.get_num_threads(),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,sealed_read=False)
    save(HERE/'PREFLIGHT.json',result);state('READY_FOR_SCIENTIFIC_TRAINING',active_process=False,pid=None);log('PREFLIGHT_PASS',**result)

if __name__=='__main__':main()
