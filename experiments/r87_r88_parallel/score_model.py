"""Score all catalogue candidates with one of the two independently trained CUDA models."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os

import numpy as np
import torch
from torch.nn.functional import normalize

from inputs import HERE, RESULTS, WORK, read, save, sha
from evidence import propose, standard
from trainer import ContrastiveNet, PeakNet


def load_model(arm):
    receipt = read(RESULTS/(arm+"_training.json"))
    path = WORK/(arm+".pt")
    assert receipt["weights"]==sha(path) and receipt["trainer"]==sha(HERE/"trainer.py")
    state = torch.load(path,weights_only=True,map_location="cuda")
    network = (ContrastiveNet if arm=="contrast" else PeakNet)(len(state["names"])).cuda().eval()
    network.load_state_dict(state["model"])
    return network,state


def molecular_vectors(arm, net, bits, prior):
    if arm=="contrast":
        return net.structures(bits)
    scale = (prior*(1.-prior)).clamp_min(.015).sqrt()
    return normalize((bits-prior)/scale,dim=-1)


def spectral_vectors(arm, network, prior, obs):
    features = torch.as_tensor(obs["spec" if arm=="contrast" else "peaks"],device="cuda")
    codes = torch.as_tensor(obs["condition"],device="cuda")
    groups = defaultdict(list)
    for i,(q,c) in enumerate(zip(obs["owner"],obs["condition"])):
        groups[(str(q),int(c))].append(i)
    output = []
    for x,c in zip(features.split(512),codes.split(512)):
        pred = network.query(x,c) if arm=="contrast" else network(x,c).sigmoid()
        output.append(pred.cpu().numpy())
    values = np.concatenate(output)
    conditions = defaultdict(list)
    for (q,_),ix in groups.items():
        conditions[q].append(values[ix].mean(axis=0))
    scale = (prior*(1.-prior)).clamp_min(.015).sqrt()
    vectors = {}
    for q,views in conditions.items():
        v = torch.as_tensor(np.mean(views,axis=0),device="cuda")
        vectors[q] = normalize((v-prior)/scale if arm=="peaks" else v,dim=0)
    return vectors


def combine(scores, anchors):
    if scores is None:
        return None
    return standard(scores) if anchors is None else .75*standard(scores)+.25*standard(anchors)


@torch.inference_mode()
def score(arm):
    first = datetime.now(timezone.utc).isoformat()
    pins = read(RESULTS/"bank_lock.json")
    assert pins["bank"]==sha(WORK/"benchmark.json") and pins["fingerprints"]==sha(WORK/"fingerprints.npy")
    assert pins["observed"]==sha(WORK/"observed.npz")
    network,state = load_model(arm)
    save(RESULTS/(arm+"_scoring_started.json"),dict(pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),
                                                   device=torch.cuda.get_device_name()))
    packed = np.load(WORK/"fingerprints.npy",mmap_mode="r",allow_pickle=False)
    width = 160 if arm=="contrast" else 2048
    encoded = torch.empty((len(packed),width),device="cuda")
    for a in range(0,len(packed),512):
        fp = torch.as_tensor(np.unpackbits(packed[a:a+512],axis=1),device="cuda",dtype=torch.float32)
        encoded[a:a+len(fp)] = molecular_vectors(arm,network,fp,state["prior"])
    with np.load(WORK/"observed.npz",allow_pickle=False) as obs:
        vectors = spectral_vectors(arm,network,state["prior"],obs)
    cases = read(WORK/"benchmark.json")
    decisions,reserve = {},{}
    for q,row in cases.items():
        genuine = swapped = None
        if row["ids"] and q in vectors:
            local = encoded[row["ids"]]
            genuine = (local @ vectors[q]).cpu().numpy()
            donor = row.get("donor")
            if donor in vectors:
                swapped = (local @ vectors[donor]).cpu().numpy()
        if row["cohort"]=="reserve":
            reserve[q] = genuine.tolist() if genuine is not None else None
        else:
            decisions[q] = dict(proposal=propose(row["base"],combine(genuine,row["two"])),
                                swapped=propose(row["base"],combine(swapped,row["swaptwo"])))
    proper = WORK/(arm+"_proposals.json")
    other = WORK/(arm+"_reserve.json")
    save(proper,decisions)
    save(other,reserve)
    torch.cuda.synchronize()
    save(RESULTS/(arm+"_scores.json"),dict(proposals=sha(proper),reserved=sha(other),model=sha(WORK/(arm+".pt")),
         bank=sha(RESULTS/"bank_lock.json"),scorer=sha(HERE/"score_model.py"),device=torch.cuda.get_device_name(),pid=os.getpid(),
         start=first,end=datetime.now(timezone.utc).isoformat(),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
         compared=len(decisions),reserve=len(reserve)))
    print(arm,len(decisions),"consultas de catálogo y",len(reserve),"reservadas para V589",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["contrast","peaks"])
    torch.set_float32_matmul_precision("highest")
    score(parser.parse_args().arm)
