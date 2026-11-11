"""Numerical backend isolation on fixed query indices; no answer/metric joins."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimee import *
from infere import loadnpz
from transfer_run import external_batch

@torch.no_grad()
def main():
    assert not(E/'BACKEND_DIAGNOSIS.json').exists()
    began=time.monotonic();cfg,data,contract,encoder,heads,tail=load()
    for h in heads.values():h.requires_grad_(False)
    tail.requires_grad_(False)
    digest=r.a.old.old.digest_model(encoder)
    pairs=np.load(c.R34/'inputs/development_pairs.npy')
    views=np.load(D/'query_views.npy');over=np.load(D/'query_condition_override.npy');mask=np.load(D/'query_override_mask.npy')
    reference={'outer':np.load(c.R63/'transfer/predictions/mass_outer.npy',mmap_mode='r'),
               'pairs':np.load(D/'query_logits.npy',mmap_mode='r'),
               'external':np.load(c.R63/'transfer/predictions/mass_external_query.npy',mmap_mode='r')}
    ext=loadnpz(c.R37/'inputs/spectra.npz');records=[]
    for panel,n in [('outer',4096),('pairs',len(views)),('external',512)]:
        for q in np.unique(np.linspace(0,n-1,64,dtype=int)):
            if panel=='outer':rows=pairs[q];batch=r.a.old.batch(data,rows[None,:])
            elif panel=='pairs':
                rows=views[q][views[q]>=0];batch=r.a.old.batch(data,rows[None,:])
                if mask[q]:batch['conditions']=torch.tensor(np.broadcast_to(over[q],(len(rows),6)).copy(),device='cuda')
            else:rows=np.flatnonzero(ext['query']==q);batch=external_batch(ext,rows)
            torch.backends.mha.set_fastpath_enabled(True)
            fast=r.encode(encoder,batch,contract,np.zeros(len(rows),int))
            torch.backends.mha.set_fastpath_enabled(False)
            pref,rep,z=prefix_forward(encoder,batch,contract);slow=features(rep,z,np.zeros(len(rows),int))
            x,padding=padded(pref);tr,tz=tail(x,padding,contract)
            vals={k:f['logits'][0].cpu().numpy() for k,f in [('fast',fast),('slow',slow)]}
            records.append(dict(panel=panel,index=int(q),fast_archive=float(abs(vals['fast']-reference[panel][q]).max()),
                slow_archive=float(abs(vals['slow']-reference[panel][q]).max()),fast_slow=float(abs(vals['fast']-vals['slow']).max()),
                untrained_tail_replay=float(abs(tz-z).max())))
        print(panel,max(x['fast_archive'] for x in records if x['panel']==panel),max(x['slow_archive'] for x in records if x['panel']==panel),flush=True)
    assert r.a.old.old.digest_model(encoder)==digest
    c.save(E/'BACKEND_DIAGNOSIS.json',dict(utc=c.utc(),seconds=time.monotonic()-began,records=records,
        no_label_join=True,no_training=True,model_unchanged=True,script_sha256=c.sha(Path(__file__))))

if __name__=='__main__':main()
