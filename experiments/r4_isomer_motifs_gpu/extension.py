"""Experiment-specific code embedded into the standalone Kaggle kernel."""
class Data(BaseData):
    def __init__(self,path,device):
        super().__init__(path,device)
        # Candidate-derived, never truth-derived: bits which differ inside the full pool.
        packed=self.a['fp_bits'];masks=[]
        for i in range(len(self.panel)):
            candidates=packed[self.a['cand_ids'][self.offsets[i]:self.offsets[i+1]]]
            varying=np.bitwise_or.reduce(candidates)^np.bitwise_and.reduce(candidates)
            masks.append(np.unpackbits(varying))
        self.varying=torch.tensor(np.stack(masks),device=device,dtype=torch.bool)
        self.mask_permutation=torch.tensor(np.random.default_rng(4400).permutation(2048),device=device)

    def training_batch(self,indices,arm):
        b=super().training_batch(indices,'fingerprint')
        b['varying']=self.varying[indices]
        b['shuffled_varying']=b['varying'][:,self.mask_permutation]
        return b

class Model(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm='fingerprint';self.variant=arm
        self.spectrum=SpectrumEncoder();self.motifs=nn.Linear(DIM,2048)
        self.log_physical_weight=nn.Parameter(torch.tensor(.54132485))

    def forward(self,b):
        logits=self.motifs(self.spectrum(b['spectra'],b['meta']))
        # Bernoulli log likelihood: candidate-independent sum(log(1-p)) cancels.
        neural=(logits.float()[:,None,:]*b['fp'][b['inverse']]).sum(-1)/8.
        score=neural+F.softplus(self.log_physical_weight)*b['physical']
        return score.masked_fill(~b['valid'],-1e4),logits

def training_loss(model,data,b,scores,aux):
    rank=F.cross_entropy(scores,torch.zeros(len(scores),device=data.device,dtype=torch.long))
    bits=F.binary_cross_entropy_with_logits(aux,b['target_fp'],pos_weight=data.pos_weight,reduction='none')
    if model.variant=='full':motif=bits.mean()
    else:
        mask=b['varying'] if model.variant=='differential' else b['shuffled_varying']
        motif=((bits*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
    return rank+.1*motif

@torch.inference_mode()
def predict(model,data,indices):
    model.eval();logits=[]
    for start in range(0,len(indices),BATCH):
        ids=indices[start:start+BATCH]
        with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=data.device.type=='cuda'):
            logits.append(model.motifs(model.spectrum(data.spectra[ids],data.meta[ids])).float())
    logits=torch.cat(logits)
    flat=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in indices])
    qid=np.repeat(np.arange(len(indices)),data.counts[indices]);parts=[]
    for start in range(0,len(flat),2048):
        rows=flat[start:start+2048]
        mids=torch.tensor(data.a['cand_ids'][rows],device=data.device,dtype=torch.long)
        qi=torch.tensor(qid[start:start+2048],device=data.device,dtype=torch.long)
        parts.append(((logits[qi]*data.fp[mids].float()).sum(-1)/8.).cpu().numpy())
    neural=np.concatenate(parts)
    scores=neural+float(F.softplus(model.log_physical_weight).detach())*data.phys_z[flat]
    ranks=[];off=0
    for i in indices:
        s=scores[off:off+data.counts[i]];t=data.truth[i]
        ranks.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)));off+=data.counts[i]
    assert np.isfinite(scores).all()
    return np.array(ranks),scores,neural

def extra_checks(data,model,b):
    mask=b['varying'];shuffled=b['shuffled_varying']
    assert torch.equal(mask.sum(-1),shuffled.sum(-1))
    assert not torch.equal(mask,shuffled)
    assert mask.dtype==torch.bool
    # Verify the full candidate pool, not the sampled negatives, defines the target mask.
    for row,i in enumerate(data.splits['train'][:2]):
        fp=data.fp[data.a['cand_ids'][data.offsets[i]:data.offsets[i+1]]].float()
        torch.testing.assert_close(mask[row],fp.amax(0)!=fp.amin(0))

def diagnostics(data):
    report={}
    for split in ('train','validation','evaluation'):
        ids=data.splits[split];collisions=0;queries_with_collision=0
        for i in ids:
            packed=data.a['fp_bits'][data.a['cand_ids'][data.offsets[i]:data.offsets[i+1]]]
            n=int(np.all(packed==packed[data.truth[i]],axis=1).sum())-1
            collisions+=n;queries_with_collision+=int(n>0)
        report[split]=dict(queries=len(ids),mean_varying_bits=float(data.varying[ids].sum(-1).float().mean()),
            targets_with_identical_fingerprint_candidate=queries_with_collision,identical_fingerprint_pairs=collisions)
    save('fingerprint_ambiguity.json',report)

