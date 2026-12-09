"""Precompute valid, formula-consistent SAFE target sequences from blind retrieval windows."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp21"))
from decoder import sha256
from ms_gpt.data.mlm_pretraining_dataset import load_molecule_tokenizer, smiles_to_fingerprint
from ms_gpt.data.posterior_aligned_dataset import encode_posterior_target
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

FINGERPRINTS = ROOT / "exp11/fingerprints/msg-aug"
PANELS = ("rypar", "ciead", "myco")


@lru_cache(maxsize=None)
def chem_formula(smiles):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))


def main():
    RDLogger.DisableLog("rdApp.*")
    tokenizer = load_molecule_tokenizer(str(ROOT / "exp21/assets/safe_gpt_base"))

    @lru_cache(maxsize=None)
    def encode(smiles):
        encoded = encode_posterior_target(smiles, tokenizer, 256, "arrow")
        if encoded is None:
            return None
        tokens, _, _ = encoded
        if tokens[0] != tokenizer.bos_token_id or tokens[-1] != tokenizer.eos_token_id:
            raise ValueError("Unexpected SAFE boundary tokens")
        bits = np.flatnonzero(smiles_to_fingerprint(smiles)).tolist()
        return dict(tokens=tokens.tolist(), bits=bits, smiles=smiles)

    for panel in PANELS:
        fp_file = FINGERPRINTS / f"{panel}.npz"
        assert sha256(fp_file) == json.loads(fp_file.with_suffix(".json").read_bytes())["output_sha256"]
        with np.load(fp_file, allow_pickle=False) as fp:
            ids = fp["molecule_id"].tolist()
            forms = dict(zip(ids, fp["formula"].tolist(), strict=True))
        masses = pd.read_csv(ROOT / "exp11/results" / f"{panel}_sim_predictions.csv").set_index("molecule_id").median_mass
        folder = ROOT / "exp11/results/retrieval/msg-aug"
        rankfile = folder / f"{panel}_ranked.parquet"
        assert sha256(rankfile) == json.loads((folder / f"{panel}_agreement_receipt.json").read_bytes())[rankfile.name]
        mist = pd.read_parquet(rankfile)
        isdb_file = ROOT / "exp19/run/blind" / panel / "isdb_ranked.parquet"
        ix = json.loads((isdb_file.parents[1] / "prediction_freeze.json").read_bytes())["panels"][panel]
        assert sha256(isdb_file) == ix["files"][isdb_file.name]
        isdb = pd.read_parquet(isdb_file)
        leaders = isdb[isdb.rank_high.eq(1) & isdb.score.gt(0)].set_index("molecule_id").metric_key
        a = mist[mist.rank_lo.le(25)]
        b = isdb[isdb.rank_low.le(5) & isdb.score.gt(0)]
        windows = pd.concat([a, b], ignore_index=True).drop_duplicates(["molecule_id", "metric_key"])
        all_rows = {}
        for mid, rows in windows.groupby("molecule_id"):
            if mid not in forms:
                continue
            f = forms[mid]
            g = rows[rows.smiles.map(chem_formula).eq(f)].sort_values("metric_key")
            if len(g) < 2 or len(g) > 60:
                continue
            candidates = {r.metric_key: encode(r.smiles) for r in g.itertuples(index=False)}
            all_rows[mid] = dict(formula=f, donor=min((i for i in ids if i != mid),
                                key=lambda i: (abs(masses[i] - masses[mid]), i)), leader=leaders.get(mid), candidates=candidates)
        out = HERE / f"{panel}_inputs.json"
        content = json.dumps(all_rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if out.exists() and out.read_bytes() != content:
            raise ValueError("Prepared candidate inputs changed")
        out.write_bytes(content)
        valid = [len(g["candidates"]) for g in all_rows.values() if None not in g["candidates"].values()]
        print(panel, "windows", len(all_rows), "complete", len(valid), "candidate pairs", sum(valid), flush=True)
    files = [HERE / "PROTOCOL.md", Path(__file__).resolve(), *(HERE / f"{p}_inputs.json" for p in PANELS)]
    (HERE / "inputs_frozen.json").write_text(json.dumps({p.name: sha256(p) for p in files}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
