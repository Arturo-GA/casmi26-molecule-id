"""R46 selectors. Only cached measurements and acquisition metadata enter gates."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('per_view', 'context', 'metadata')
SEEDS = (420, 421, 422)

def settings():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 1280), nn.GELU(), nn.Dropout(.1), nn.Linear(1280, 320), nn.Dropout(.1))
    def forward(self, x):
        return x + self.layer(x)

class Selector(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        self.project = nn.Linear(346, 320)
        if arm == 'per_view':
            self.layers = nn.Sequential(*[Residual() for _ in range(3)])
        else:
            # Explicit distinct layers, not identical cloned initial parameters.
            self.layers = nn.ModuleList([nn.TransformerEncoderLayer(320, 8, 1280, .1, activation='gelu', batch_first=True, norm_first=True) for _ in range(2)])
        self.norm = nn.LayerNorm(320)
        self.gate = nn.Linear(320, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
    def forward(self, x, valid):
        assert valid.any(1).all()
        if self.arm == 'metadata':
            x = torch.cat((torch.zeros_like(x[..., :320]), x[..., 320:342], torch.zeros_like(x[..., 342:])), -1)
        z = self.project(x)
        if self.arm == 'per_view':
            z = self.layers(z)
        else:
            for layer in self.layers:
                z = layer(z, src_key_padding_mask=~valid)
        logits = self.gate(self.norm(z)).squeeze(-1).masked_fill(~valid, -torch.inf)
        return logits.softmax(-1)

def indices(offsets, ids):
    lengths = np.diff(offsets)[ids]
    slots = np.arange(6)[None, :]
    valid = slots < lengths[:, None]
    ix = offsets[ids, None] + np.minimum(slots, lengths[:, None] - 1)
    return ix, valid

def weights_for(net, features, offsets):
    net.eval()
    result = np.empty((len(offsets) - 1, 6), np.float32)
    with torch.inference_mode():
        for lo in range(0, len(result), 128):
            hi = min(lo + 128, len(result))
            ix, valid = indices(offsets, np.arange(lo, hi))
            x = torch.tensor(np.asarray(features[ix]), device='cuda')
            mask = torch.tensor(valid, device='cuda')
            result[lo:hi] = net(x, mask).cpu().numpy()
    return result

def checkpoint(path, payload):
    disk()
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)

class FitData:
    def __init__(self):
        self.view = loadz(HERE / 'inputs/fit_views.npz')
        self.negatives = np.load(HERE / 'inputs/fit_negatives_alias_filtered.npy')
        self.features = np.load(HERE / 'cache/fit_features.npy', mmap_mode='r')
        self.logits = np.load(HERE / 'cache/fit_logits.npy', mmap_mode='r')
        self.bits = np.load(R32 / 'data/fingerprints_train.npy', mmap_mode='r')
        stats = read(R34 / 'inputs/target_statistics.json')
        self.weight = torch.tensor(stats['positive_weight'], dtype=torch.float32, device='cuda')
        self.active = torch.tensor(stats['fp_active'], dtype=torch.bool, device='cuda')
    def batch(self, ids, seed):
        ix, valid = indices(self.view['offsets'], ids)
        rng = np.random.default_rng(seed)
        visible = valid & (rng.random(valid.shape) >= .2)
        empty = ~visible.any(1)
        # Draw among actual views, without always favoring the original first view.
        for row in np.flatnonzero(empty):
            visible[row, rng.integers(valid[row].sum())] = True
        identity = self.view['identity_indices'][ids]
        candidates = np.column_stack((identity, self.negatives[ids]))
        candidate_valid = candidates >= 0
        bits = np.unpackbits(self.bits[np.maximum(candidates, 0)], axis=-1).astype(np.float32)
        return dict(features=torch.tensor(np.asarray(self.features[ix]), device='cuda'),
                    logits=torch.tensor(np.asarray(self.logits[ix]), device='cuda'),
                    valid=torch.tensor(visible, device='cuda'),
                    bits=torch.tensor(bits, device='cuda'),
                    candidate_valid=torch.tensor(candidate_valid, device='cuda'))
    def loss(self, weights, b):
        mean = (weights[..., None] * b['logits']).sum(1)
        scores = torch.einsum('bd,bkd->bk', mean, b['bits']) / 10
        scores = scores.masked_fill(~b['candidate_valid'], -1e9)
        rank = F.cross_entropy(scores, torch.zeros(len(mean), dtype=torch.long, device='cuda'))
        fp = F.binary_cross_entropy_with_logits((mean + self.weight.log())[:, self.active], b['bits'][:, 0, self.active], pos_weight=self.weight[self.active])
        count = b['valid'].sum(1).float()
        kl = (weights * (weights.clamp_min(1e-12).log() + count.log()[:, None])).sum(1).mean()
        loss = rank + .1 * fp + .01 * kl
        return loss, (rank, fp, kl)
