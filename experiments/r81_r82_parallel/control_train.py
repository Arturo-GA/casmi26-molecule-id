"""Single-energy ablations on the exact molecules and train/validation split of R82."""
import hashlib
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from features import FP_SIZE, MZ_BINS, fingerprint, forward, spectrum_vector
from train import heldout_isomers, read_rows


def normalize(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


def materialize_controls(file, plan):
    n = len(plan["row"])
    xs = np.zeros((n, FP_SIZE), np.uint8)
    ends = np.zeros((2, n, 2 * MZ_BINS), np.float32)
    supported = np.zeros((2, n), bool)
    formulas = np.full(n, "", object)
    smiles = np.full(n, None, object)
    positions = {**{r: (0, i) for i, r in enumerate(plan["row"])},
                 **{r: (1, i) for i, r in enumerate(plan["row_hi"])}}
    assert len(positions) == 2 * n
    cols = ["adduct", "collision_energy_ev", "ingest_lib", "instrument_type", "normalized_smiles", "molecular_formula",
            "collision_energy_orig_units", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for row, obs in read_rows(file, list(positions), cols):
        end, i = positions[row]
        assert obs["adduct"] == "[M+H]+" and obs["collision_energy_ev"] == [[40.], [60.]][end]
        assert obs["collision_energy_orig_units"] == "eV" and obs["ingest_lib"] == "enveda-180" and obs["instrument_type"] == "timsTOF"
        smi = obs["normalized_smiles"]
        assert smiles[i] is None or smiles[i] == smi
        smiles[i] = smi
        if end == 0:
            bits = fingerprint(smi)
            if bits is not None:
                xs[i] = bits
                formulas[i] = obs["molecular_formula"]
        vec = spectrum_vector(obs["precursor_mz"], obs["ms2_mzs"], obs["ms2_normalized_intensities"])
        if vec is not None:
            ends[end, i] = vec
            supported[end, i] = True
    valid = supported.all(axis=0) & np.asarray([bool(f) for f in formulas])
    return xs[valid], ends[:, valid], plan["validation"][valid].astype(bool), formulas[valid]


def fit_end(x, y, valid):
    import torch
    from torch import nn
    torch.manual_seed(8201)
    torch.cuda.manual_seed_all(8201)
    torch.set_num_threads(2)
    model = nn.Sequential(nn.Linear(FP_SIZE, 256), nn.ReLU(), nn.Linear(256, y.shape[1])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    mean = y[~valid].mean(axis=0, dtype=np.float64).astype(np.float32)
    targets = torch.from_numpy(y - mean).cuda()
    data = torch.from_numpy(x).cuda()
    order = np.flatnonzero(~valid)
    rng = np.random.default_rng(8201)
    for epoch in range(12):
        rng.shuffle(order)
        for start in range(0, len(order), 512):
            ids = torch.as_tensor(order[start:start + 512], device="cuda")
            loss = ((model(data[ids].float()) - targets[ids]) ** 2).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    weights = dict(w1=model[0].weight.detach().cpu().numpy(), b1=model[0].bias.detach().cpu().numpy(),
                   w2=model[2].weight.detach().cpu().numpy(), b2=model[2].bias.detach().cpu().numpy(), mean=mean)
    with torch.no_grad():
        preds = np.concatenate([model(torch.as_tensor(part, device="cuda").float()).cpu().numpy()
                                for part in np.array_split(x[valid], max(1, int(valid.sum()) // 512))])
    np.testing.assert_allclose(preds[:12], forward(weights, x[valid][:12].astype(np.float32)), atol=5e-4, rtol=1e-3)
    return weights, normalize(preds), normalize(y[valid] - mean)


def run(arm, train_path, plan_path, output, pins):
    import torch
    from rdkit import rdBase
    start = time.monotonic()
    assert arm == "r83" and torch.cuda.is_available() and rdBase.rdkitVersion == "2026.03.3"
    print(arm, torch.cuda.get_device_name(0), flush=True)
    with train_path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == pins["train"]
    with np.load(plan_path, allow_pickle=False) as plan:
        x, ends, valid, formulas = materialize_controls(train_path, plan)
    assert int((~valid).sum()) == pins["fit"] and int(valid.sum()) == pins["valid"]
    stats, arrays, predictions, actual = {}, {}, [], []
    for i, name in enumerate(("low", "high")):
        weights, pred, target = fit_end(x, ends[i], valid)
        predictions.append(pred)
        actual.append(target)
        arrays.update({name + "_" + k: v for k, v in weights.items()})
        stats[name] = heldout_isomers("r82", pred, target, formulas[valid], [])
    stats["average"] = heldout_isomers("r82", np.concatenate(predictions, axis=1), np.concatenate(actual, axis=1), formulas[valid], [])
    assert all(s["queries"] == pins["internal_queries"] for s in stats.values())
    path = output / (arm + "_model.npz")
    np.savez_compressed(path, **arrays)
    with path.open("rb") as f:
        model_sha = hashlib.file_digest(f, "sha256").hexdigest()
    receipt = dict(arm=arm, protocol=pins["protocol"], roster=pins["plan"], source=pins["train"], trainer=pins["trainer"],
                   features=pins["features"], model_sha=model_sha, fit=int((~valid).sum()), validation=int(valid.sum()),
                   internal_isomers=stats, seconds=round(time.monotonic() - start), device=torch.cuda.get_device_name(0))
    (output / (arm + "_receipt.json")).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt), flush=True)
