import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *
def main():
    assert not (HERE/'checks/smoke.json').exists();settings();start=time.monotonic();nets,opts,sched=build();contract=Targets();data=Inputs()
    initial={a:original.digest_model(n) for a,n in nets.items()};assert len(set(initial.values()))==1
    x={k:np.load(HERE/f'inputs/train_0_{k}.npy') for k in ('pairs','ids','negatives','focus','random')}
    lengths=np.diff(data.a['offsets']);order=np.argsort(lengths[x['pairs']].sum(1),kind='stable');ix=order[:8]
    b=data.batch(x['pairs'][ix].reshape(-1));t=contract.get(x['ids'][ix],x['negatives'][ix],require_fit=True)
    f=torch.tensor(np.unpackbits(x['focus'][ix],axis=1),device='cuda',dtype=torch.float32);r=torch.tensor(np.unpackbits(x['random'][ix],axis=1),device='cuda',dtype=torch.float32)
    for value in (0,1):torch.testing.assert_close((f*(t['fp']==value)).sum(1),(r*(t['fp']==value)).sum(1),rtol=0,atol=0)
    net=nets['discriminative_bits'];net.eval()
    with torch.no_grad():
        out=net(b,decode_masked=False);_,v,_=contract.outputs(out);aux=float(extra_loss(v,t['fp'],f))
        a=v.reshape(8,2,-1).mean(1).cpu().numpy();y=t['fp'].cpu().numpy();mask=f.cpu().numpy();manual=[]
        for i in range(8):
            terms=[]
            for label in (0,1):
                take=(mask[i]>0)&(y[i]==label)
                if take.any():terms.append(np.logaddexp(0,a[i,take]*(1-2*label)).mean())
            manual.append(np.mean(terms))
        assert abs(aux-float(np.mean(manual)))<1e-5
        before=float(original.loss_terms(out,t,contract,read(HERE/'config.json'))[0]+.25*extra_loss(v,t['fp'],f))
        # Batch composition and order must not be a predictor.
        rev=data.batch(x['pairs'][ix][::-1].reshape(-1));_,vr,_=contract.outputs(net(rev,decode_masked=False))
        diff=float((vr.reshape(8,2,-1).flip(0)-v.reshape(8,2,-1)).abs().max());assert diff<.002
    begin=time.monotonic()
    for s in range(20):
        for opt in opts.values():
            for group in opt.param_groups:group['lr']=2e-4
        update(nets,opts,sched,b,t,contract,f,r,s)
    net.eval()
    with torch.no_grad():
        out=net(b,decode_masked=False);_,v,_=contract.outputs(out)
        after=float(original.loss_terms(out,t,contract,read(HERE/'config.json'))[0]+.25*extra_loss(v,t['fp'],f))
    assert after<before*.95,(before,after)
    assert all(original.digest_model(n)!=initial[a] for a,n in nets.items())
    # Confirm source representations and all source-fit restrictions without using development.
    roles=np.load(R34/'inputs/identity_role.npy');masks=0
    for e in range(4):
        ids=np.load(HERE/f'inputs/train_{e}_ids.npy');neg=np.load(HERE/f'inputs/train_{e}_negatives.npy');assert (roles[ids]==0).all() and (roles[neg[neg>=0]]==0).all()
        focus=np.load(HERE/f'inputs/train_{e}_focus.npy');rand=np.load(HERE/f'inputs/train_{e}_random.npy');truth=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')[ids]
        lut=np.array([i.bit_count() for i in range(256)])
        np.testing.assert_array_equal(lut[focus&truth].sum(1),lut[rand&truth].sum(1))
        np.testing.assert_array_equal(lut[focus&~truth].sum(1),lut[rand&~truth].sum(1));masks+=len(ids)
    result=dict(status='PASS_TECHNICAL',utc=utc(),seconds=time.monotonic()-start,technical_steps=20,technical_weights_discarded=True,
        initial_digests=initial,technical_loss_before=before,technical_loss_after=after,extra_loss_numpy_error=abs(aux-float(np.mean(manual))),
        reordered_batch_max_logit_error=diff,matched_masks_checked=masks,short_batch_step_seconds=(time.monotonic()-begin)/20,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads())
    save(HERE/'checks/smoke.json',result);log('SMOKE_PASS',**result)
if __name__=='__main__':main()
