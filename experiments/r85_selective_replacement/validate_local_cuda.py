"""Replay the frozen R85 neural validation on a local GPU and exercise an isolated training step."""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common import CACHE, HERE, ROOT, read, save, sha
from net import load_spectra


def predict(bits, context, weights):
    chemical = torch.relu(bits @ weights["chem_w"].T + weights["chem_b"])
    gain, shift = (context @ weights["ctx_w"].T + weights["ctx_b"]).chunk(2, dim=1)
    hidden = torch.relu(chemical * (1 + torch.tanh(gain)) + shift)
    return hidden @ weights["out_w"].T + weights["out_b"]


def cpu_reference(bits, context, weights):
    chemical = np.maximum(0, bits @ weights["chem_w"].T + weights["chem_b"])
    gain, shift = np.split(context @ weights["ctx_w"].T + weights["ctx_b"], 2, axis=1)
    hidden = np.maximum(0, chemical * (1 + np.tanh(gain)) + shift)
    return hidden @ weights["out_w"].T + weights["out_b"]


def cosine(prediction, target):
    norms = np.linalg.norm(prediction, axis=1) * np.linalg.norm(target, axis=1)
    return (prediction * target).sum(axis=1) / np.maximum(1e-8, norms)


def training_step(bits, context, target, frozen):
    names = ("chem_w", "chem_b", "ctx_w", "ctx_b", "out_w", "out_b")
    params = {name: torch.nn.Parameter(frozen[name].detach().clone()) for name in names}
    optimizer = torch.optim.AdamW(params.values(), lr=1e-4)
    before = predict(bits, context, params)
    loss = (before - target).square().sum(dim=1).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    optimizer.step()
    with torch.no_grad():
        after = (predict(bits, context, params) - target).square().sum(dim=1).mean()
        changed = (params["out_w"] - frozen["out_w"]).abs().max().item()
    assert changed > 0 and torch.isfinite(after)
    return dict(fit_spectra=len(bits), loss_before=loss.item(), loss_after=after.item(),
                maximum_output_weight_change=changed, saved_weights=False)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Esta comprobación requiere una GPU CUDA visible para PyTorch.")
    start = time.perf_counter()
    device = torch.device("cuda", 0)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    receipt = read(HERE / "net_receipt.json")
    weights_file = CACHE / "r85_model.npz"
    plan_file = CACHE / "net_plan.npz"
    data_file = ROOT / "data/train.parquet"
    assert sha(weights_file) == receipt["model_sha"] and sha(plan_file) == receipt["roster"]
    assert sha(data_file) == receipt["source"]
    with np.load(plan_file, allow_pickle=False) as archive:
        val = archive["validation"].astype(bool)
        sample = val.copy()
        fit_indices = np.flatnonzero(~val)
        sample[np.random.default_rng(85090).choice(fit_indices, 512, replace=False)] = True
        plan = {k: archive[k] if k == "names" else archive[k][sample] for k in archive.files}
    x, y, cond, validation = load_spectra(data_file, plan)
    assert validation.sum() == receipt["validation"] and (~validation).any()
    with np.load(weights_file, allow_pickle=False) as archive:
        weights = dict(archive)
    weights_gpu = {k: torch.from_numpy(a).to(device) for k, a in weights.items() if k != "names"}
    bits = torch.from_numpy(x).to(device, dtype=torch.float32)
    codes = torch.from_numpy(cond).to(device)
    context = weights_gpu["context"][codes]
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        target = (torch.from_numpy(y).to(device) - weights_gpu["means"][codes]) @ weights_gpu["basis"]
        prediction = torch.cat([predict(b, c, weights_gpu) for b, c in
                                zip(bits.split(512), context.split(512))])
    got = prediction.cpu().numpy()[validation]
    expected = cpu_reference(x[validation].astype(np.float32), weights["context"][cond[validation]], weights)
    np.testing.assert_allclose(got, expected, rtol=2e-4, atol=3e-5)
    target_np = target.cpu().numpy()[validation]
    local = {}
    deltas = []
    for i, name in enumerate(weights["names"]):
        select = cond[validation] == i
        archived = receipt["by_condition"][str(name)]
        assert select.sum() == archived["n"]
        pred, obs = got[select], target_np[select]
        result = dict(n=int(select.sum()), correct=float(cosine(pred, obs).mean()),
                      permuted=float(cosine(pred, np.roll(obs, 1, axis=0)).mean()))
        deltas.extend(abs(result[k] - archived[k]) for k in ("correct", "permuted"))
        local[str(name)] = result
    assert max(deltas) < 1e-5
    fit = torch.as_tensor(np.flatnonzero(~validation), device=device)
    step = training_step(bits[fit], context[fit], target[fit], weights_gpu)
    torch.cuda.synchronize(device)
    assert sha(weights_file) == receipt["model_sha"]
    result = dict(
        utc=datetime.now(timezone.utc).isoformat(), device=torch.cuda.get_device_name(device),
        memory_mib=round(torch.cuda.get_device_properties(device).total_memory / 2**20),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        torch=str(torch.__version__), cuda=torch.version.cuda, python=str(Path(sys.executable)),
        model_sha=receipt["model_sha"], validation_spectra=len(got), conditions=len(local),
        largest_absolute_prediction_difference=float(np.abs(got - expected).max()),
        largest_absolute_kaggle_cosine_difference=max(deltas), fit_step=step, by_condition=local,
        seconds=round(time.perf_counter() - start, 2))
    save(HERE / "local_cuda_check.json", result)
    print(result["device"], result["validation_spectra"], result["conditions"], result["fit_step"]["fit_spectra"],
          result["largest_absolute_kaggle_cosine_difference"], result["seconds"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
