"""Score an enumerated candidate sequence conditioned on observed or donor spectra."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from prepare import FINGERPRINTS, HERE, PANELS, ROOT, sha256
from decoder import OmegaConf, construct_queries, formula_str_to_vec, load_model

MODEL = ROOT / "exp21"
CONDITIONS = 7


def score_window(model, tokenizer, record, signal, donor, thresholds, device):
    f = record["formula"]
    query_bits = np.vstack([construct_queries("density_calibrated_band", p, num_queries=3,
                                              threshold_low=thresholds[0], threshold_high=thresholds[1])
                            for p in [signal, donor]])
    candidates = sorted(record["candidates"].items(), key=lambda item: len(item[1]["tokens"]))
    output = []
    for start in range(0, len(candidates), 8):
        chunk = candidates[start:start + 8]
        size = len(chunk)
        width = max(len(v["tokens"]) for _, v in chunk)
        tokens = np.full((size, width), tokenizer.pad_token_id, dtype=np.int64)
        mask = np.zeros((size, width), dtype=np.int64)
        fp = np.zeros((size, CONDITIONS, 4096), dtype=np.float32)
        fp[:, :6, :] = query_bits
        for i, (_, c) in enumerate(chunk):
            n = len(c["tokens"])
            tokens[i, :n] = c["tokens"]
            mask[i, :n] = 1
            fp[i, 6, c["bits"]] = 1
        token = torch.from_numpy(tokens).to(device).repeat_interleave(CONDITIONS, dim=0)
        valid = torch.from_numpy(mask).to(device).repeat_interleave(CONDITIONS, dim=0)
        form = torch.from_numpy(formula_str_to_vec(f)).to(device).repeat(size * CONDITIONS, 1)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(input_ids=token, fingerprint=torch.from_numpy(fp.reshape(-1, 4096)).to(device),
                           formula_vec=form, attention_mask=valid).logits
        target = token[:, 1:].masked_fill(valid[:, 1:].eq(0), -100)
        loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), target, ignore_index=-100, reduction="none")
        avg = (-loss.sum(1) / valid[:, 1:].sum(1)).cpu().numpy().reshape(size, CONDITIONS)
        if not np.isfinite(avg).all() or np.any(avg > 1e-6):
            raise ValueError("Invalid conditional log probabilities")
        for (k, _), likelihood in zip(chunk, avg, strict=True):
            real = float(likelihood[:3].mean())
            control = float(likelihood[3:6].mean())
            own = float(likelihood[6])
            output.append((k, real, control, own, real - own, control - own))
    return output


def main():
    frozen = json.loads((HERE / "inputs_frozen.json").read_bytes())
    assert all(sha256(HERE / name) == expected for name, expected in frozen.items())
    checkpoint = MODEL / "assets/mlm/ms_gpt_mlm.pt"
    adapter = MODEL / "assets/mist_official_massspecgym"
    assert sha256(checkpoint) == "e6ac34e9b1767b130ae4d51e39c0fc8921c3ca458d3b69d514ba636ee7883e55"
    assert sha256(adapter / "adapter_model.safetensors") == "c569dc0db373569668c9d55998acad0d8f6772d638917c226d1878bb57583b69"
    opt = SimpleNamespace(checkpoint=checkpoint, tokenizer=MODEL / "assets/safe_gpt_base", adapter=adapter)
    cfg = OmegaConf.load(MODEL / "upstream/configs/mlm_pretraining.yaml")
    device = torch.device("cuda:0")
    torch.set_num_threads(3)
    model, tokenizer = load_model(opt, cfg, device)
    calibration = json.loads((adapter / "training_config.json").read_bytes())
    thresholds = [calibration["threshold_low"], calibration["threshold_high"]]
    outputs = {}
    for panel in PANELS:
        path = HERE / f"{panel}_scores.parquet"
        rows = json.loads((HERE / f"{panel}_inputs.json").read_bytes())
        source = FINGERPRINTS / f"{panel}.npz"
        assert sha256(source) == json.loads(source.with_suffix(".json").read_bytes())["output_sha256"]
        with np.load(source, allow_pickle=False) as data:
            fps = dict(zip(data["molecule_id"], data["probabilities"], strict=True))
        records = []
        for i, (mid, record) in enumerate(rows.items(), 1):
            if None in record["candidates"].values():
                continue
            pred = score_window(model, tokenizer, record, fps[mid], fps[record["donor"]], thresholds, device)
            records.extend((mid, record["leader"], *scores) for scores in pred)
            if i % 25 == 0:
                print(panel, i, len(rows), flush=True)
        frame = pd.DataFrame(records, columns=["molecule_id", "isdb", "metric_key", "absolute", "donor_absolute",
                                               "structure_reference", "relative", "donor_relative"])
        frame.to_parquet(path, index=False)
        outputs[path.name] = sha256(path)
    (HERE / "prediction_freeze.json").write_text(json.dumps(dict(outputs=outputs, protocol=sha256(HERE / "PROTOCOL.md"),
                                                                 inference=sha256(Path(__file__).resolve()),
                                                                 calibration=thresholds), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
