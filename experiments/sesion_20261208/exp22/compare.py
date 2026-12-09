"""Compare native multi-energy feature pooling with averaging per-scan MIST posteriors."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "exp11"), str(ROOT / "exp09/runtime")]
from encode import ScaledMIST, collate_spectrum_only, make_features
from formula_gate import formula
from rank_mist import active_bits
from run import PROTON, canonical, read_lotus


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(panel, lotus, model):
    source = ROOT / "exp13" / panel
    blind = source / "blind.parquet"
    stamp = json.loads((source / "manifest.json").read_bytes())
    assert digest(blind) == stamp["query_sha256"]
    selection = source / "prediction/selection_blind.json"
    receipt = json.loads((source / "prediction/predictions_manifest.json").read_bytes())
    assert receipt["files"][selection.name] == digest(selection)
    selected = json.loads(selection.read_bytes())
    scans = pd.read_parquet(blind).sort_values(["molecule_id", "energy"]).copy()
    if panel == "rypar_same_method":
        archived = pd.read_parquet(ROOT / "exp03/panel/blind/casmi_blind_panel.parquet")
        instruments = archived[archived.adduct.eq("[M+H]+")].set_index("molecule_id").instrument_type
        scans["instrument_type"] = scans.molecule_id.map(instruments)
        assert scans.instrument_type.notna().all()
    else:
        scans["instrument_type"] = "timsTOF"
    candidates, inputs, isdb = {}, [], {}
    for mid, g in scans.groupby("molecule_id"):
        options = selected[mid]["candidates"]
        if not options:
            continue
        top = max(r["lotus"] for r in options)
        best = [r for r in options if r["lotus"] == top]
        if top <= 0 or len(best) != 1:
            continue
        f, _ = formula(best[0]["smiles"])
        mass = float(g.precursor_mz.median() - PROTON)
        if not f or not 157 <= mass <= 500:
            continue
        isdb[mid] = best[0]["key"]
        window = lotus.window(mass)
        window = window[lotus.offset[window + 1] > lotus.offset[window]]
        candidates[mid] = [(canonical(lotus.smiles[i]), active_bits(lotus.smiles[i])) for i in window
                           if formula(lotus.smiles[i])[0] == f]
        for scan in g.itertuples(index=False):
            inputs.append(dict(molecule_id="mean|" + mid, spectrum_id=f"{mid}_{scan.energy}", formula=f,
                               precursor_mz=scan.precursor_mz, adduct=scan.adduct, instrument_type=scan.instrument_type,
                               ms2_mzs=scan.ms2_mzs, ms2_normalized_intensities=scan.ms2_normalized_intensities))
        inputs.append(dict(molecule_id="pool|" + mid, spectrum_id=mid + "_all", formula=f,
                           precursor_mz=mass+PROTON, adduct="[M+H]+", instrument_type=g.instrument_type.iloc[0],
                           ms2_mzs=np.concatenate(g.ms2_mzs.to_list()),
                           ms2_normalized_intensities=np.concatenate(g.ms2_normalized_intensities.to_list())))
    with TemporaryDirectory(dir=HERE) as t:
        rows, mids, _ = make_features(pd.DataFrame(inputs), Path(t))
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = collate_spectrum_only(rows[start:start+32])
            batch.pop("row_indices")
            pred, _ = model(batch)
            probabilities.extend(pred.float().numpy())
    per_query = pd.DataFrame(probabilities, index=mids).groupby(level=0).mean()
    ranked = []
    for tag, series in per_query.iterrows():
        arm, mid = tag.split("|", 1)
        p = series.to_numpy()
        norm = np.linalg.norm(p)
        best = {}
        for k, bits in candidates[mid]:
            if k and len(bits) and norm > 0:
                value = float(p[bits].sum() / (norm * np.sqrt(len(bits))))
                best[k] = max(best.get(k, 0), value)
        ranked.extend((mid, arm, k, value, isdb[mid]) for k, value in best.items())
    df = pd.DataFrame(ranked, columns=["molecule_id", "arm", "key", "score", "isdb_key"])
    df["r"] = df.groupby(["molecule_id", "arm"]).score.rank(method="max", ascending=False)
    path = HERE / f"{panel}_blind.parquet"
    df.to_parquet(path, index=False)
    return {"query_sha256": digest(blind), "selection_sha256": digest(selection),
            "prediction_sha256": digest(path), "queries": int(scans.molecule_id.nunique()),
            "encoded_by_arm": {arm: len({t for t in per_query.index if t.startswith(arm + "|")})
                               for arm in ("mean", "pool")}}


def main():
    ckpt = ROOT / "exp11/models/mist_msg_aug.ckpt"
    assert digest(ckpt) == "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177"
    torch.set_num_threads(4)
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = ScaledMIST(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["ema_model"], strict=True)
    model.eval()
    lotus = read_lotus(ROOT / "exp01/data/lotus_pos")
    report = {p: build(p, lotus, model) for p in ("rypar_same_method", "enveda")}
    report["protocol_sha256"] = digest(HERE / "PROTOCOL.md")
    (HERE / "freeze.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
