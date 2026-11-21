"""Two separate CUDA experiments sharing only the curated input and acquisition split."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inputs import HERE, RESULTS, WORK, read, save, sha


class ContrastiveNet(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.spectral = nn.Linear(1024,512)
        self.setting = nn.Embedding(settings,512)
        nn.init.normal_(self.setting.weight,std=.03)
        self.readout = nn.Sequential(nn.LayerNorm(512),nn.GELU(),nn.Dropout(.12),nn.Linear(512,160))
        self.chemical = nn.Sequential(nn.Linear(2048,384),nn.LayerNorm(384),nn.GELU(),nn.Linear(384,160))

    def query(self, x, conditions):
        return F.normalize(self.readout(self.spectral(16.*x)+self.setting(conditions)),dim=-1)

    def structures(self, bits):
        return F.normalize(self.chemical(bits),dim=-1)


class PeakNet(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.product = nn.Embedding(1025,64)
        self.loss_mass = nn.Embedding(1025,64)
        self.setting = nn.Embedding(settings,64)
        self.register_buffer("frequencies",torch.tensor([1/16,1/4,1.,2.,4.,8.])*2*torch.pi)
        self.detail = nn.Linear(27,64)
        self.tokens = nn.Sequential(nn.LayerNorm(64),nn.GELU(),nn.Linear(64,96),nn.GELU())
        self.attention = nn.Linear(96,4)
        self.output = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,512),nn.GELU(),nn.Dropout(.15),nn.Linear(512,2048))

    def forward(self, x, cond):
        mass = x[:,:,:2]
        intensity = x[:,:,2:3]
        phases = mass.unsqueeze(-1)*self.frequencies
        detail = torch.cat((phases.sin().flatten(2),phases.cos().flatten(2),mass/512.,intensity),dim=-1)
        bins = torch.floor(mass+.5).long().clamp(0,1024)
        h = self.product(bins[:,:,0])+self.loss_mass(bins[:,:,1])+self.detail(detail)+self.setting(cond)[:,None,:]
        z = self.tokens(h)
        logits = self.attention(z).masked_fill(intensity.eq(0),-1e4)
        pooled = torch.bmm(logits.softmax(1).transpose(1,2),z)
        return self.output(pooled.flatten(1))


def batches(indices, masses, rng, arm):
    if arm=="peaks":
        ordered = rng.permutation(indices)
    else:
        proximity = masses[indices]+rng.uniform(-.12,.12,len(indices))
        ordered = indices[np.argsort(proximity,kind="stable")]
        blocks = [ordered[i:i+32] for i in range(0,len(ordered),32)]
        ordered = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
    return [ordered[i:i+256] for i in range(0,len(ordered),256)]


def contrastive_loss(network, x, c, y, group):
    scores = network.query(x,c) @ network.structures(y).T / .075
    target = torch.arange(len(y),device=y.device)
    repeats = group[:,None].eq(group[None,:])
    repeats.fill_diagonal_(False)
    scores = scores.masked_fill(repeats,-1.e4)
    return .5*(F.cross_entropy(scores,target)+F.cross_entropy(scores.T,target))


def utc():
    return datetime.now(timezone.utc).isoformat()


def train(arm):
    if not torch.cuda.is_available():
        raise RuntimeError("El protocolo requiere una GPU CUDA local.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    seed = int(os.environ.get("CASMI_SEED","87017" if arm=="contrast" else "88017"))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    cfg = read(RESULTS/"inputs.json")
    data = WORK/"training.npz"
    assert sha(data)==cfg["spectra"] and sha(HERE/"inputs.py")==cfg["encoder"]
    assert sha(HERE/"PROTOCOL.txt")==cfg["protocol"]
    with np.load(data,allow_pickle=False) as z:
        features = torch.from_numpy(z["spec" if arm=="contrast" else "peaks"]).cuda()
        labels = torch.from_numpy(z["bits"]).cuda()
        c = torch.from_numpy(z["settings"].astype(np.int64)).cuda()
        groups = torch.from_numpy(z["group"].astype(np.int64)).cuda()
        mass, valid, names = z["mass"], z["validation"], z["names"].tolist()
    fit, val = np.flatnonzero(~valid),np.flatnonzero(valid)
    prior = labels[fit].float().mean(0).clamp(.0005,.9995)
    weight = prior.pow(-.25).clamp(max=5.)
    weight /= weight.mean()
    if arm=="contrast":
        net = ContrastiveNet(len(names)).cuda()
    else:
        net = PeakNet(len(names)).cuda()
        with torch.no_grad():
            net.output[-1].bias.copy_(prior.logit())
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01)
    def loss(ix):
        target = labels[ix].float()
        if arm=="contrast":
            return contrastive_loss(net,features[ix],c[ix],target,groups[ix])
        return F.binary_cross_entropy_with_logits(net(features[ix],c[ix]),target,weight=weight)
    check = [torch.as_tensor(i,device="cuda") for i in batches(val,mass,np.random.default_rng(87018),arm)]
    torch.cuda.synchronize()
    first = utc()
    info = dict(arm=arm,device=torch.cuda.get_device_name(),cuda=torch.version.cuda,pid=os.getpid(),start=first,
                torch=str(torch.__version__),inputs=cfg["spectra"],seed=seed)
    save(RESULTS/(arm+"_running.json"),info)
    print(arm,"CUDA",info["pid"],first,flush=True)
    start, end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    best, history = float("inf"),[]
    path = WORK/(arm+".pt")
    for epoch in range(1,17):
        net.train()
        for indices in batches(fit,mass,rng,arm):
            ix = torch.as_tensor(indices,device="cuda")
            optimizer.zero_grad(set_to_none=True)
            l = loss(ix)
            l.backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            total = sum(loss(ix)*len(ix) for ix in check)
            v = (total/len(val)).item()
        if not np.isfinite(v):
            raise ValueError("Pérdida no finita")
        history.append(v)
        if v<best:
            best = v
            partial = path.with_suffix(".partial")
            torch.save(dict(arm=arm,names=names,prior=prior.detach().cpu(),model=net.state_dict(),epoch=epoch),partial)
            os.replace(partial,path)
        if epoch in (1,4,8,12,16):
            print(arm,"época",epoch,"validación",round(v,6),flush=True)
    end.record()
    torch.cuda.synchronize()
    result = dict(**info,end=utc(),cuda_elapsed_seconds=round(start.elapsed_time(end)/1000.,2),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),fit=len(fit),validation=len(val),
                  conditions=len(names),best_epoch=int(np.argmin(history))+1,validation_history=history,
                  weights=sha(path),protocol=cfg["protocol"],trainer=sha(HERE/"trainer.py"),
                  parameters=sum(p.numel() for p in net.parameters()))
    save(RESULTS/(arm+"_training.json"),result)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",result)
    print(arm,"completado",result["cuda_elapsed_seconds"],"s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["contrast","peaks"])
    train(parser.parse_args().arm)
