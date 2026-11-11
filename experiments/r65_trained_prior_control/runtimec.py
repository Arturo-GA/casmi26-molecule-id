import sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from commonc import *
import runtime65 as a
import numpy as np
import torch
from torch import nn

class CandidatePrior(nn.Module):
    def __init__(self, core, centroid):
        super().__init__()
        self.core = core
        self.register_buffer('centroid', centroid.detach().clone())

    def forward(self, fingerprints, global_mean, contexts, logits, base_scores):
        n = len(fingerprints)
        constant_mean = self.centroid.mean(0)[None,:].expand(n,-1)
        return self.core(fingerprints, constant_mean, [self.centroid]*n,
                         torch.zeros_like(logits), base_scores)

def init_heads(cfg, include_reused=False):
    centroid = torch.as_tensor(np.load(B/'fit_centroid.npy'), device='cuda')
    assert centroid.shape == (2,320) and centroid.dtype == torch.float32
    heads, digests = {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        core = a.Compatibility(cfg['width']).to('cuda')
        prior = CandidatePrior(copy.deepcopy(core), centroid)
        assert a.old.old.digest_model(core) == a.old.old.digest_model(prior.core)
        digests[str(seed)] = a.old.old.digest_model(core)
        if seed != 65065 or include_reused:
            heads[f'query_{seed}'] = core
        heads[f'prior_{seed}'] = prior
    return heads, digests

def load(include_reused=False):
    _, data, contract, encoder, unused = a.load()
    del unused
    cfg = c.read(C/'config.json')
    heads, digests = init_heads(cfg, include_reused)
    return cfg, data, contract, encoder, heads, digests

@torch.no_grad()
def encode(encoder, batch, contract, owners):
    out = encoder(batch, decode_masked=False)
    _, logits, _ = contract.outputs(out)
    owners = np.asarray(owners, int)
    assert len(owners) == len(out['representation'])
    ids = np.unique(owners)
    assert np.array_equal(ids, np.arange(len(ids)))
    globals_, means, zs = [], [], []
    for i in ids:
        ix = torch.as_tensor(np.flatnonzero(owners == i), device='cuda')
        g = out['representation'][ix]
        globals_.append(g); means.append(g.mean(0)); zs.append(logits[ix].mean(0))
    return dict(global_mean=torch.stack(means), globals=globals_, logits=torch.stack(zs),
                spectrum_logits=logits)

def get_inputs():
    return tuple(np.load(c.R63/'inputs'/name) for name in
                 ('train_pairs.npy','train_bounds.npy','mass_candidates.npy','mass_positive.npy'))

def optimizers(heads, cfg):
    return {name:torch.optim.AdamW(head.parameters(), **cfg['optimizer']) for name,head in heads.items()}

