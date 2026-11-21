"""Train one private Kaggle model and export weights with an independent reference evaluation."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from features import ADDUCTS, FP_SIZE, MZ_BINS, SIGNS, fingerprint, forward, log_probabilities, spectrum_vector


def read_rows(file, wanted, columns):
    index = np.sort(np.asarray(wanted))
    assert len(np.unique(index)) == len(index)
    source = pq.ParquetFile(file)
    offset = 0
    for rg in range(source.num_row_groups):
        n = source.metadata.row_group(rg).num_rows
        a, b = np.searchsorted(index, [offset, offset + n])
        selected = index[a:b]
        if len(selected):
            group = source.read_row_group(rg, columns=columns, use_threads=False).take(pa.array(selected - offset))
            yield from zip(selected, group.to_pylist())
        offset += n
    assert index[0] >= 0 and index[-1] < offset


def materialize(arm, file, plan):
    n = len(plan["row"])
    inputs = np.zeros((n, FP_SIZE), dtype=np.uint8)
    valid_structure = np.zeros(n, dtype=bool)
    formula = np.full(n, "", dtype=object)
    mass = np.zeros(n, np.float32)
    if arm == "r81":
        positions = {r: (i, 0) for i, r in enumerate(plan["row"])}
        targets = ((plan["label"][:, None] >> np.arange(len(ADDUCTS))) & 1).astype(np.float32)
    else:
        positions = {**{r: (i, -1) for i, r in enumerate(plan["row"])},
                     **{r: (i, 1) for i, r in enumerate(plan["row_hi"])}}
        assert len(positions) == 2 * n
        targets = np.zeros((n, 2 * MZ_BINS), dtype=np.float32)
        energy_support = np.zeros(n, dtype=np.int8)
        paired_smi = np.empty(n, dtype=object)
        paired_smi.fill(None)
    columns = ["normalized_smiles", "molecular_formula", "precursor_mz", "instrument_type", "ingest_lib", "adduct"]
    if arm == "r82":
        columns += ["ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "collision_energy_orig_units"]
    for row, obs in read_rows(file, list(positions), columns):
        i, sign = positions[row]
        assert obs["instrument_type"] == "timsTOF" and obs["ingest_lib"] == "enveda-180"
        if sign <= 0:
            bits = fingerprint(obs["normalized_smiles"])
            if bits is not None:
                inputs[i] = bits
                valid_structure[i] = True
            formula[i] = obs["molecular_formula"]
            mass[i] = float(obs["precursor_mz"])
        if arm == "r82":
            smi = obs["normalized_smiles"]
            if paired_smi[i] is not None:
                assert paired_smi[i] == smi
            paired_smi[i] = smi
            assert obs["adduct"] == "[M+H]+" and obs["collision_energy_orig_units"] == "eV"
            assert obs["collision_energy_ev"] == [40. if sign < 0 else 60.]
            value = spectrum_vector(obs["precursor_mz"], obs["ms2_mzs"], obs["ms2_normalized_intensities"])
            if value is not None:
                targets[i] += sign * value
                energy_support[i] += 1
    valid = valid_structure if arm == "r81" else valid_structure & (energy_support == 2)
    valid &= np.asarray([bool(x) for x in formula])
    return inputs[valid], targets[valid], plan["validation"][valid].astype(bool), formula[valid], mass[valid]


def adduct_targets(targets, fit):
    supported = targets[fit].sum(axis=0) >= 50
    assert supported[0] and supported[6]
    normalized = targets * supported
    for sign in SIGNS:
        block = normalized[:, sign]
        block /= np.maximum(block.sum(axis=1, keepdims=True), 1.)
    return normalized, supported


def heldout_isomers(arm, preds, actual, formulas, supported):
    from collections import defaultdict
    groups = defaultdict(list)
    for i, f in enumerate(formulas):
        groups[f].append(i)
    scores, chance, wins, wins_chance = [], [], [], []
    for ids in groups.values():
        if len(ids) < 2:
            continue
        ix = np.asarray(ids)
        pred = preds[ix]
        for j, query in enumerate(ix):
            if arm == "r81":
                prof = [k for k in range(len(ADDUCTS)) if k not in (0, 6) and supported[k] and actual[query, k] > 0]
                if not prof:
                    continue
                values = pred[:, prof].mean(axis=1)
            else:
                target = actual[query]
                values = (pred @ target) / np.maximum(1e-8, np.linalg.norm(pred, axis=1) * np.linalg.norm(target))
            greater = int((values > values[j] + 1e-6).sum())
            tied = int((abs(values - values[j]) <= 1e-6).sum())
            ranks = np.arange(greater + 1, greater + tied + 1)
            scores.append(np.where(ranks <= 25, 1 / ranks, 0.).mean())
            wins.append((1. / tied) if greater == 0 else 0.)
            chance.append(np.sum(1. / np.arange(1, min(25, len(ids)) + 1)) / len(ids))
            wins_chance.append(1. / len(ids))
    return dict(queries=len(scores), mrr25=float(np.mean(scores)) if scores else None,
                random_mrr25=float(np.mean(chance)) if scores else None,
                top1=float(np.mean(wins)) if wins else None, random_top1=float(np.mean(wins_chance)) if wins else None)


def loss_for(arm, output, target, support):
    import torch
    if arm == "r82":
        return ((output - target) ** 2).sum(dim=1).mean()
    logits = output.masked_fill(~support[None, :], -1e4)
    active = torch.stack([target[:, s].sum(dim=1) for s in SIGNS], dim=1).sum(dim=1)
    loss = sum(-(target[:, s] * torch.log_softmax(logits[:, s], dim=1)).sum(dim=1) for s in SIGNS)
    return (loss / active.clamp(min=1)).mean()


def run(arm, train_path, plan_path, output, pins):
    import torch
    from torch import nn
    from rdkit import rdBase
    start = time.monotonic()
    assert torch.cuda.is_available() and rdBase.rdkitVersion == "2026.03.3"
    print(arm, torch.cuda.get_device_name(0), "lectura del train oficial", flush=True)
    with train_path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == pins["train"]
    with np.load(plan_path, allow_pickle=False) as arrays:
        x, y, validation, formula, _ = materialize(arm, train_path, arrays)
    fit = ~validation
    assert fit.sum() >= 200 and validation.sum() >= 30
    if arm == "r81":
        y, supported = adduct_targets(y, fit)
        mean = np.zeros(y.shape[1], np.float32)
    else:
        supported = np.ones(y.shape[1], dtype=bool)
        mean = y[fit].mean(axis=0, dtype=np.float64).astype(np.float32)
        y -= mean
    print(arm, "fit", int(fit.sum()), "validation", int(validation.sum()), "preparacion s", round(time.monotonic() - start), flush=True)
    seed = 8101 if arm == "r81" else 8201
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    model = nn.Sequential(nn.Linear(FP_SIZE, 256), nn.ReLU(), nn.Linear(256, y.shape[1])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    data = torch.from_numpy(x).cuda()
    targets = torch.from_numpy(y).cuda()
    support = torch.from_numpy(supported).cuda()
    indices = np.flatnonzero(fit)
    random = np.random.default_rng(seed)
    for epoch in range(12):
        random.shuffle(indices)
        for offset in range(0, len(indices), 512):
            batch = torch.as_tensor(indices[offset:offset + 512], device="cuda")
            loss = loss_for(arm, model(data[batch].float()), targets[batch], support)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in (0, 5, 11):
            print(arm, "epoca", epoch + 1, "perdida del ultimo lote", float(loss.detach()), flush=True)
    weights = dict(w1=model[0].weight.detach().cpu().numpy(), b1=model[0].bias.detach().cpu().numpy(),
                   w2=model[2].weight.detach().cpu().numpy(), b2=model[2].bias.detach().cpu().numpy(),
                   mean=mean, supported=supported)
    with torch.no_grad():
        predicted = np.concatenate([model(torch.as_tensor(batch, device="cuda").float()).cpu().numpy()
                                    for batch in np.array_split(x[validation], max(1, int(validation.sum()) // 512))])
    np.testing.assert_allclose(predicted[:12], forward(weights, x[validation][:12].astype(np.float32)), atol=5e-4, rtol=1e-3)
    if arm == "r81":
        predicted = log_probabilities(predicted, supported)
    internal = heldout_isomers(arm, predicted, y[validation], formula[validation], supported)
    file = output / (arm + "_model.npz")
    np.savez_compressed(file, **weights)
    with file.open("rb") as h:
        model_sha = hashlib.file_digest(h, "sha256").hexdigest()
    report = dict(arm=arm, protocol=pins["protocol"], roster=pins["plan"], source=pins["train"],
                  features=pins["features"], trainer=pins["trainer"], model_sha=model_sha, fit=int(fit.sum()),
                  validation=int(validation.sum()), supported=[a for a, keep in zip(ADDUCTS, supported) if keep] if arm == "r81" else [],
                  epochs=12, device=torch.cuda.get_device_name(0), seconds=round(time.monotonic() - start), internal_isomers=internal)
    (output / (arm + "_receipt.json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)
