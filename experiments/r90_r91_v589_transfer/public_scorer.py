"""Build the development-only evidence and score it with the actual V589 checkpoints."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = HERE.parent
WORK = ROOT / ".cache/r90_transfer"
RESULTS = HERE / "results"
WORK.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
R80 = ROOT / ".cache/r80_polarity"
R86 = EXP / "r86_inverse_fingerprint"
R74 = EXP / "r74_v589_amine_transfer"
BANK = ROOT / ".cache/r86_inverse/r80_spectral_bank.json"
MODELS = {"public": EXP/"r48_public_base_transfer/cache/public_bundle", "v80": R74/"run/v80"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, obj):
    partial = path.with_name(path.name + f".{os.getpid()}.tmp")
    partial.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(partial, path)


def development():
    ids = pd.read_csv(EXP/"r81_r82_parallel/catalog_by_query.csv", usecols=["query"]).iloc[:, 0]
    assert len(ids) == ids.nunique() == 301
    return set(ids)


def prepare():
    ids = development()
    lock = read(R86/"results/confirmation_lock.json")
    assert sha(BANK) == lock["bank"] and sha(R80/"queries.parquet") == lock["pins"]["spectra"]
    bank = read(BANK)
    assert ids <= set(bank) and len(set(bank)-ids) == 199
    queries = pd.read_parquet(R80/"queries.parquet")
    queries = queries[queries.molecule_id.isin(ids)]
    assert set(queries.molecule_id) == ids
    queries.to_parquet(WORK/"dev_queries.parquet", index=False)
    rows = [(q,i,True,s,k) for q in sorted(ids) for i,(s,k,_) in enumerate(bank[q]["pool"],1)]
    evidence = pd.DataFrame(rows, columns=["molecule_id","baseline_rank","processed","smiles","key"])
    evidence.to_parquet(WORK/"dev_pool.parquet", index=False)
    pins = dict(queries=sha(WORK/"dev_queries.parquet"), evidence=sha(WORK/"dev_pool.parquet"),
                bank=lock["bank"], n=len(ids), empty=len(ids-set(evidence.molecule_id)),
                rows=len(rows), spectra=len(queries), protocol=sha(HERE/"PROTOCOL.txt"))
    save(RESULTS/"r91_inputs.json", pins)
    print(pins, flush=True)


def run(arm):
    import torch
    sys.path.insert(0, str(ROOT/"research/r67_class3_generation_audit/source0480/modules"))
    from neural_scores import score

    pins = read(RESULTS/"r91_inputs.json")
    assert pins["protocol"] == sha(HERE/"PROTOCOL.txt")
    evidence, queries = WORK/"dev_pool.parquet", WORK/"dev_queries.parquet"
    assert sha(evidence) == pins["evidence"] and sha(queries) == pins["queries"]
    weights = MODELS[arm]/"final_model.pt"
    assert sha(weights) == read(R74/"run/control_lock.json")[arm]
    device = torch.cuda.get_device_name()
    print(arm, device, pins["rows"], flush=True)
    output = WORK/f"dev_{arm}.parquet"
    score(weights.parent, weights.name, evidence, queries, output, device="cuda")
    records = pd.read_parquet(output, columns=["molecule_id","neural_ok"])
    assert len(records) == pins["rows"]
    receipt = dict(arm=arm, device=device, weights=sha(weights), output=sha(output),
                   scorer=sha(ROOT/"research/r67_class3_generation_audit/source0480/modules/neural_scores.py"),
                   valid=int(records.groupby("molecule_id").neural_ok.all().sum()), rows=len(records))
    save(RESULTS/f"r91_{arm}.json", receipt)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["prepare", *MODELS])
    arm = parser.parse_args().arm
    prepare() if arm == "prepare" else run(arm)
