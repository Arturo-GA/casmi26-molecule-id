"""Apply saved Enveda heads to the candidate rows supplied by experiment 1."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from rdkit import RDLogger

from compare_heads import ADDUCTS, describe_structure, features, initialize_chemistry_worker, model


def load_spectral_features(train_path, query_keys):
    collected = defaultdict(list)
    keys = pa.array(sorted(query_keys), type=pa.string())
    columns = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    parquet = pq.ParquetFile(train_path)
    np_groups = [
        i for i in range(parquet.num_row_groups)
        if "enveda-np-examples" in parquet.read_row_group(i, columns=["ingest_lib"])[
            "ingest_lib"
        ].unique().to_pylist()
    ]
    for batch in parquet.iter_batches(columns=columns, row_groups=np_groups, batch_size=16384):
        rows = batch.filter(
            pc.and_(pc.is_in(batch["inchikey14"], value_set=keys), pc.equal(batch["ingest_lib"], "enveda-np-examples"))
        )
        rows = rows.filter(pc.is_in(rows["adduct"], value_set=pa.array(list(ADDUCTS))))
        for row in rows.to_pylist():
            spectra = collected[row["inchikey14"]]
            if len(spectra) < 3:
                feature = features(row)
                if feature is not None:
                    spectra.append(feature)
    return {key: torch.tensor(np.stack(spectra)) for key, spectra in collected.items() if spectra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("heads", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)

    rows = pq.read_table(args.candidates, columns=["query_raw_key", "source_smiles"])
    grouped = defaultdict(list)
    for position, (key, smiles) in enumerate(zip(rows["query_raw_key"].to_pylist(), rows["source_smiles"].to_pylist())):
        if key and smiles:
            grouped[key].append((position, smiles))
    spectra = load_spectral_features(args.train, grouped)
    unique_smiles = sorted({smiles for key in spectra for _, smiles in grouped[key]})
    print(f"Preparing {len(unique_smiles)} unique candidate SMILES", flush=True)
    fingerprints = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_chemistry_worker) as executor:
        for smiles, description in zip(unique_smiles, executor.map(describe_structure, unique_smiles, chunksize=64)):
            if description is not None:
                fingerprints[smiles] = description[2]

    models = {}
    scores = {}
    for arm, states in torch.load(args.heads, map_location="cpu", weights_only=True).items():
        models[arm] = []
        scores[arm] = [None] * len(rows)
        for state in states:
            net = model(0)
            net.load_state_dict(state)
            models[arm].append(net.eval())

    with torch.inference_mode():
        for key, candidates in grouped.items():
            if key not in spectra:
                continue
            supported = [(position, fingerprints[smiles]) for position, smiles in candidates
                         if smiles in fingerprints]
            if not supported:
                continue
            positions, vectors = zip(*supported)
            matrix = torch.tensor(np.stack(vectors)).float()
            for arm, nets in models.items():
                logits = torch.stack([net(spectra[key]).mean(dim=0) for net in nets]).mean(dim=0)
                for position, score in zip(positions, (matrix @ logits).tolist()):
                    scores[arm][position] = score

    output = args.output.with_suffix(".tmp")
    for arm in ("bce", "contrastive"):
        rows = rows.append_column(arm, pa.array(scores[arm], type=pa.float32()))
    pq.write_table(rows, output)
    output.replace(args.output)
    print(f"{len(rows)} rows, {len(grouped)} query keys, {len(spectra)} with spectra, "
          f"{rows['bce'].null_count} rows without scores", flush=True)


if __name__ == "__main__":
    main()
