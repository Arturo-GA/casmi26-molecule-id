"""Train a spectrum-to-Morgan model from scratch on the project's local CUDA device."""
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import CACHE85, EXP, R85, RESULTS, ROOT, WORK, read, save, sha
from net import load_spectra


class FingerprintNet(nn.Module):
    def __init__(self, conditions):
        super().__init__()
        self.input = nn.Linear(1024, 512)
        self.condition = nn.Embedding(conditions, 512)
        self.norm = nn.LayerNorm(512)
        self.residual = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Dropout(.15), nn.Linear(512, 512))
        self.output = nn.Sequential(nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 2048))
        nn.init.normal_(self.condition.weight, std=.02)

    def forward(self, spectra, settings):
        h = self.norm(self.input(spectra * 16.) + self.condition(settings))
        return self.output(h + self.residual(h))


def train():
    start = time.monotonic()
    seed = int(os.environ.get("CASMI_SEED", 86013))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise RuntimeError("R86 requiere CUDA local")
    device = torch.device("cuda")
    print("RTX", torch.cuda.get_device_name(), "· preparando espectros", flush=True)
    protocol = sha(EXP / "PROTOCOL.txt")
    pins = read(R85 / "references.json")
    plan = CACHE85 / "net_plan.npz"
    data = ROOT / "data/train.parquet"
    assert sha(plan) == pins["plan"] and sha(data) == pins["train"]
    with np.load(plan, allow_pickle=False) as roster:
        bits, spectra, condition, valid = load_spectra(data, roster)
        names = roster["names"].tolist()
    x = torch.from_numpy(spectra).to(device)
    y = torch.from_numpy(bits).to(device)
    c = torch.from_numpy(condition).to(device)
    fit = torch.from_numpy(np.flatnonzero(~valid)).to(device)
    val = torch.from_numpy(np.flatnonzero(valid)).to(device)
    previous = read(R85 / "net_receipt.json")
    assert (len(fit), len(val)) == (previous["fit"], previous["validation"])
    prior = y[fit].float().mean(0).clamp(.0005, .9995)
    weight = prior.pow(-.25).clamp(max=5)
    weight /= weight.mean()
    model = FingerprintNet(len(names)).to(device)
    with torch.no_grad():
        model.output[-1].bias.copy_(prior.logit())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.01)
    path = WORK / "fingerprint.pt"
    best = float("inf")
    history = []
    for epoch in range(1, 21):
        model.train()
        order = fit[torch.randperm(len(fit), device=device)]
        for ix in order.split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[ix], c[ix]), y[ix].float(), weight=weight)
            loss.backward()
            optimizer.step()
        model.eval()
        total = torch.zeros((), device=device)
        with torch.inference_mode():
            for ix in val.split(512):
                total += len(ix) * F.binary_cross_entropy_with_logits(model(x[ix], c[ix]), y[ix].float(), weight=weight)
        v = (total / len(val)).item()
        if not np.isfinite(v):
            raise ValueError("pérdida de validación no finita")
        history.append(v)
        if v < best:
            best = v
            tmp = path.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(), prior=prior, names=names, epoch=epoch), tmp)
            os.replace(tmp, path)
        if epoch == 1 or epoch % 5 == 0:
            print("época", epoch, "pérdida validación", round(v, 6), flush=True)
    receipt = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=str(torch.__version__),
                   fit=len(fit), validation=len(val), dimensions=2048, conditions=len(names), seed=seed,
                   validation_loss=history, best_epoch=int(np.argmin(history))+1, model=sha(path),
                   source=pins["train"], roster=pins["plan"], protocol=protocol, trainer=sha(EXP / "train.py"),
                   trainable_parameters=sum(p.numel() for p in model.parameters()),
                   peak_memory_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                   seconds=round(time.monotonic()-start, 1))
    save(RESULTS / "training.json", receipt)
    if "CASMI_RUN_DIR" in os.environ:
        from pathlib import Path
        save(Path(os.environ["CASMI_RUN_DIR"]) / "metrics.json", receipt)
    print("pesos guardados", receipt["model"], flush=True)


if __name__ == "__main__":
    train()
