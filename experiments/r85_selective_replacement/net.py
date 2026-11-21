"""Forward MS/MS model with adduct and energy conditioning and a fit-only spectral basis."""
import hashlib
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def load_spectra(file, plan):
    from features import fingerprint, spectrum_vector
    try:
        from features import energy_values, setting
    except ImportError:
        from conditions import energy_values, setting
    ids, cond, names = plan["row"], plan["cond"], plan["names"]
    assert (np.diff(ids) > 0).all()
    x = np.zeros((len(ids),2048),np.uint8)
    y = np.zeros((len(ids),1024),np.float32)
    ok = np.zeros(len(ids),bool)
    source = pq.ParquetFile(file)
    offset = 0
    cols = ["normalized_smiles","ingest_lib","instrument_type","adduct","ionization_mode","collision_energy_ev",
            "collision_energy_orig","collision_energy_orig_units","precursor_mz","ms2_mzs","ms2_normalized_intensities"]
    for rg in range(source.num_row_groups):
        n=source.metadata.row_group(rg).num_rows
        a,b=ids.searchsorted([offset,offset+n])
        if b>a:
            part=source.read_row_group(rg,columns=cols).take(pa.array(ids[a:b]-offset))
            for i,r in enumerate(part.to_pylist(),a):
                ev=energy_values(r["collision_energy_ev"],r["collision_energy_orig"],r["collision_energy_orig_units"])
                assert r["instrument_type"]=="timsTOF" and r["ingest_lib"]=="enveda-180" and setting(r["adduct"],ev)==names[cond[i]]
                bits=fingerprint(r["normalized_smiles"])
                v=spectrum_vector(r["precursor_mz"],r["ms2_mzs"],r["ms2_normalized_intensities"])
                if bits is not None and v is not None:
                    x[i],y[i],ok[i]=bits,v,True
        offset+=n
    assert ids[-1]<offset
    return x[ok], y[ok], cond[ok].astype(np.int64), plan["validation"][ok].astype(bool)


def run(arm, train_path, plan_path, output, pins):
    import torch
    from torch import nn
    from rdkit import rdBase
    from features import condition_vector
    start=time.monotonic()
    assert arm=="r85" and rdBase.rdkitVersion=="2026.03.3"
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(85018)
    torch.cuda.manual_seed_all(85018)
    torch.set_num_threads(2 if device.type=="cuda" else 4)
    with train_path.open("rb") as handle:
        assert hashlib.file_digest(handle,"sha256").hexdigest()==pins["train"]
    with np.load(plan_path,allow_pickle=False) as plan:
        x,y,c,v=load_spectra(train_path,plan)
        names=plan["names"].copy()
    means=np.stack([y[(~v)&(c==j)].mean(0,dtype=np.float64).astype(np.float32) for j in range(len(names))])
    assert np.isfinite(means).all() and (~v).sum()>1000 and v.sum()>100
    yz=torch.from_numpy(y-means[c]).to(device)
    fit=np.flatnonzero(~v)
    subset=np.random.default_rng(85019).choice(fit,min(30000,len(fit)),replace=False)
    _,_,basis=torch.pca_lowrank(yz[subset],q=100,center=False,niter=3)
    basis=basis[:,:96].contiguous()
    targets=yz@basis
    fp=torch.from_numpy(x).to(device)
    cond=torch.from_numpy(np.stack([condition_vector(name) for name in names])).to(device)
    settings=torch.from_numpy(c).to(device)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.structure=nn.Linear(2048,256)
            self.context=nn.Linear(cond.shape[1],512)
            self.output=nn.Linear(256,96)
        def forward(self, bits, meta):
            chem=torch.relu(self.structure(bits))
            gain,bias=self.context(meta).chunk(2,dim=-1)
            return self.output(torch.relu(chem*(1+torch.tanh(gain))+bias))
    model=Model().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(85020)
    for epoch in range(16):
        rng.shuffle(fit)
        for start_i in range(0,len(fit),512):
            i=torch.as_tensor(fit[start_i:start_i+512],device=device)
            pred=model(fp[i].float(),cond[settings[i]])
            loss=((pred-targets[i])**2).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in (0,7,15):
            print("epoca",epoch+1,"perdida",float(loss.detach()),flush=True)
    def arr(t):
        return t.detach().cpu().numpy()
    weights=dict(chem_w=arr(model.structure.weight),chem_b=arr(model.structure.bias),ctx_w=arr(model.context.weight),
                 ctx_b=arr(model.context.bias),out_w=arr(model.output.weight),out_b=arr(model.output.bias),
                 means=means,basis=arr(basis),names=names,context=arr(cond))
    valid=np.flatnonzero(v)
    with torch.no_grad():
        pv=np.concatenate([arr(model(fp[i].float(),cond[settings[i]])) for i in np.array_split(valid,max(1,len(valid)//512))])
    raw=x[valid[:10]].astype(np.float32)
    hid=np.maximum(0., raw@weights["chem_w"].T+weights["chem_b"])
    scale,shift=np.split(weights["context"][c[valid[:10]]]@weights["ctx_w"].T+weights["ctx_b"],2,axis=1)
    check=np.maximum(0.,hid*(1.+np.tanh(scale))+shift)@weights["out_w"].T+weights["out_b"]
    np.testing.assert_allclose(pv[:10],check,rtol=.002,atol=.0005)
    target=arr(targets[valid])
    def cosine(a,b):
        return (a*b).sum(1)/np.maximum(1e-8,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    by_condition={}
    for j,name in enumerate(names):
        take=np.flatnonzero(c[valid]==j)
        if len(take)>1:
            by_condition[str(name)]=dict(n=len(take),correct=float(cosine(pv[take],target[take]).mean()),
                                         permuted=float(cosine(pv[take],target[np.roll(take,1)]).mean()))
    file=output/"r85_model.npz"
    np.savez_compressed(file,**weights)
    with file.open("rb") as h:
        digest=hashlib.file_digest(h,"sha256").hexdigest()
    receipt=dict(arm=arm,model_sha=digest,protocol=pins["protocol"],source=pins["train"],roster=pins["plan"],
                 features=pins["features"],trainer=pins["trainer"],fit=int((~v).sum()),validation=int(v.sum()),
                 by_condition=by_condition, seconds=round(time.monotonic()-start),device=torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU")
    (output/"r85_receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print("R85 finalizado",receipt["fit"],receipt["validation"],receipt["seconds"],flush=True)
