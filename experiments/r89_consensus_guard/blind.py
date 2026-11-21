"""Freeze the R89 and comparator actions on fresh, anonymized spectra."""
import numpy as np
import torch

from config import EXP, PREV_RESULTS, PREV_WORK, R86, RESULTS, WORK, WORK86, read, save, sha
from bank import observed_features
from catalog_trial import candidate_sets
from confirmation import views
from evidence import baseline, inverse_vectors, mix, propose, standard
from features import fingerprint
from guard import percentile, protected_action
from protected import model
from run import admitted, materialize
from score_model import combine, load_model, molecular_vectors, spectral_vectors
from shortlists import normalized_readouts, projected, queries, short


@torch.inference_mode()
def score():
    p = read(RESULTS/"panel.json")
    assert p["queries"]==sha(WORK/"queries.parquet") and p["protocol"]==sha(EXP/"PROTOCOL.txt")
    prev = read(PREV_RESULTS/"verification.json")
    assert prev["report"]==sha(PREV_RESULTS/"metrics.json")
    frozen = read(PREV_RESULTS/"calibration.json")
    thresholds = {k:v["chosen"]["threshold"] for k,v in frozen["policies"].items()}
    old_threshold = read(R86/"results/calibration.json")["inverse"]["chosen"]["threshold"]
    hold = queries(WORK/"queries.parquet")
    older = queries(PREV_WORK/"hold_queries.parquet")
    replay = set(sorted(older)[:32])|{"X87_0864"}
    scans = {**hold,**{q:older[q] for q in replay}}
    anchors,mass = views(scans)
    pools,identify = candidate_sets(mass)
    structures = sorted({s for items in pools.values() for s in items})
    index = {s:i for i,s in enumerate(structures)}
    print("Consultas",len(hold),"estructuras",len(structures),flush=True)
    contrast,cw = load_model("contrast")
    peaks,pw = load_model("peaks")
    previous = torch.load(WORK86/"fingerprint.pt",weights_only=True,map_location="cuda")
    assert previous["names"]==pw["names"]==cw["names"]
    assert sha(WORK86/"fingerprint.pt")==read(R86/"results/training.json")["model"]
    obs = observed_features(scans,pw["names"])
    v87 = spectral_vectors("contrast",contrast,cw["prior"],obs)
    v88 = spectral_vectors("peaks",peaks,pw["prior"],obs)
    _,v86,_ = inverse_vectors(scans,[])
    aligned_prior = torch.equal(previous["prior"],pw["prior"])
    chem87 = torch.empty((len(structures),160),device="cuda")
    chem86 = torch.empty((len(structures),2048),device="cuda")
    chem88 = chem86 if aligned_prior else torch.empty_like(chem86)
    weights,_ = model()
    tensors = [{k:torch.as_tensor(v,device="cuda") for k,v in w.items() if k in ("w1","b1","w2","b2")} for w in weights]
    factors = [np.empty((len(structures),257),np.float32) for _ in weights]
    for a in range(0,len(structures),512):
        chunk = np.stack([fingerprint(s) for s in structures[a:a+512]])
        x = torch.as_tensor(chunk,device="cuda",dtype=torch.float32)
        sl = slice(a,a+len(x))
        chem86[sl] = molecular_vectors("peaks",None,x,previous["prior"])
        chem87[sl] = molecular_vectors("contrast",contrast,x,cw["prior"])
        if not aligned_prior:
            chem88[sl] = molecular_vectors("peaks",None,x,pw["prior"])
        for out,w in zip(factors,tensors):
            h = torch.relu(x@w["w1"].T+w["b1"])
            norm = torch.linalg.vector_norm(h@w["w2"].T+w["b2"],dim=1,keepdim=True).clamp_min(1.e-8)
            out[sl] = torch.cat((h/norm,1./norm),dim=1).cpu().numpy()
    # Check the batched local CUDA readouts against the frozen original implementation.
    check = np.linspace(0,len(structures)-1,137,dtype=int)
    ref = normalized_readouts([structures[i] for i in check],weights)
    for a,b in zip(factors,ref):
        np.testing.assert_allclose(a[check],b,atol=2.e-5,rtol=2.e-4)
    rows, signals, lists = {},{},{}
    for q,items in pools.items():
        ix = [index[s] for s in items]
        keys = [identify(s) for s in items]
        two = None
        if q in anchors and items:
            s = projected(factors,ix,weights,anchors[q])
            lists[q] = short(items,keys,s,mass[q])
            two = s.mean(1)
        else:
            lists[q] = dict(smiles=items[:25],keys=keys[:25],n=min(25,len(items)),eligible=False,proposal=None)
        z86 = (chem86[ix]@v86[q]).cpu().numpy() if items and q in v86 else None
        z87 = (chem87[ix]@v87[q]).cpu().numpy() if items and q in v87 else None
        z88 = (chem88[ix]@v88[q]).cpu().numpy() if items and q in v88 else None
        signals[q] = (two,z86,z87,z88)
        rows[q] = dict(keys=keys)
    base85 = baseline(scans,lists)
    historical = read(PREV_WORK/"hold_actions.json")
    prior_cases = read(PREV_WORK/"benchmark.json")
    for q,r in rows.items():
        keys = r["keys"]
        two,inv,contrast_score,peak_score = signals[q]
        start = base85[q]
        a = admitted(propose(start,mix(inv,two)),old_threshold)
        base = materialize(dict(base=start,keys=keys),a)
        cc = combine(contrast_score,two)
        raw = admitted(propose(base,cc),thresholds["contrast"])
        old = admitted(propose(base,standard(two) if two is not None else None),thresholds["two_next"])
        act = None
        if raw is not None:
            new = raw[1]
            supports = [v[base] for v in (cc,inv,peak_score,two) if v is not None]
            act = protected_action(base,set(range(min(25,len(keys)))),new,cc[new],cc[base],supports)
            if q=="X87_0864":
                r["historic_percentiles_at_original_eviction"] = [float(percentile(v)[raw[0]]) for v in supports]
        r.update(base=base,contrast=raw,two_next=old,guard=act)
        for candidate in (raw,old,act):
            materialize(r,candidate)
        if q in replay:
            assert start==prior_cases[q]["base85"] and base==prior_cases[q]["base"] and keys==prior_cases[q]["keys"]
            assert raw==historical[q]["contrast"] and old==historical[q]["two_next"]
    file = WORK/"blind.json"
    save(file,rows)
    save(RESULTS/"lock.json",dict(predictions=sha(file),guard=sha(EXP/"guard.py"),producer=sha(EXP/"blind.py"),
         protocol=sha(EXP/"PROTOCOL.txt"),panel=p["queries"],prior_calibration=sha(PREV_RESULTS/"calibration.json"),
         prior_weights={a:sha(PREV_WORK/(a+".pt")) for a in ("contrast","peaks")},new_queries=len(hold),
         baseline_queries_replayed=len(replay),unique_candidates=len(structures),device=torch.cuda.get_device_name()))
    print("Decisiones selladas",len(hold),"y réplicas",len(replay),flush=True)


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    score()
