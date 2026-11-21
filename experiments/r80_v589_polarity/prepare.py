"""Build the blind timsTOF queries and a separate reference-exclusion list."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = HERE.parent
CACHE = ROOT / ".cache/r80_polarity"
PANEL = EXP / "r79_v589_candidate_audit/comparacion_500.csv"
IDENTITIES = EXP / "r70_parent_feasibility_census/upload/reference_identity_lookup.parquet"
STRUCTURES = EXP / "r27_fragment_presence_student/sources/structures.parquet"
ADDUCTS = {
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.write_text(data, encoding="utf-8")


def closure(refs, keys):
    """Close on metric identity, raw connectivity and the curated alias group."""
    active = refs.metric_key.isin(keys)
    while True:
        part = refs.loc[active]
        expanded = (refs.metric_key.isin(part.metric_key.dropna()) |
                    refs.inchikey14.isin(part.inchikey14.dropna()) |
                    refs.group_token.isin(part.group_token.dropna()))
        if expanded.equals(active):
            return part
        active = expanded


def read_panel_spectra(roster, refs):
    schema = pq.read_schema(ROOT / "data/test.parquet").remove_metadata()
    spectral = [col for col in schema.names if col not in ("molecule_id", "spectrum_id")]
    names = refs.set_index("normalized_smiles").metric_key
    libraries = roster.set_index("identidad").biblioteca
    source = pq.ParquetFile(ROOT / "data/train.parquet")
    spectra, offset = [], 0
    for i in range(source.num_row_groups):
        meta = source.read_row_group(i, columns=["normalized_smiles", "ingest_lib", "instrument_type",
                                                  "adduct", "ionization_mode"], use_threads=False).to_pandas()
        key = meta.normalized_smiles.map(names)
        keep = (meta.ingest_lib.eq(key.map(libraries)) & meta.instrument_type.eq("timsTOF")
                & meta.adduct.isin(ADDUCTS))
        take = np.flatnonzero(keep.to_numpy())
        if len(take):
            subset = meta.iloc[take]
            expected = np.where(subset.adduct.str.endswith("+"), "positive", "negative")
            assert np.array_equal(expected, subset.ionization_mode), "Inconsistent polarity"
            table = source.read_row_group(i, columns=spectral, use_threads=False).take(pa.array(take))
            for j, row in zip(take, table.to_pylist()):
                assert len(row["ms2_mzs"]) == len(row["ms2_normalized_intensities"])
                spectra.append((key.iloc[j], offset + int(j), row))
        offset += len(meta)
    return spectra, schema


def main():
    assert rdBase.rdkitVersion == "2026.03.3"
    CACHE.mkdir(exist_ok=True, parents=True)
    roster = pd.read_csv(PANEL, usecols=["identidad", "biblioteca", "esqueleto",
                         "fuente_coconut", "anotacion_cid", "comparte_esqueleto_r74_r78"])
    assert len(roster) == roster.identidad.nunique() == 500
    assert roster.groupby("biblioteca").size().eq(250).all()
    lookup = pd.read_parquet(IDENTITIES)
    structures = pd.read_parquet(STRUCTURES, columns=["smiles", "inchikey14"])
    refs = lookup.merge(structures, left_on="normalized_smiles", right_on="smiles", validate="one_to_one")
    hidden = closure(refs, set(roster.identidad))
    assert set(roster.identidad) <= set(hidden.metric_key)
    unsupported = closure(refs, set(roster.loc[~(roster.fuente_coconut | roster.anotacion_cid), "identidad"]))
    assert set(unsupported.group_token).isdisjoint(
        hidden[hidden.metric_key.isin(roster.loc[roster.fuente_coconut | roster.anotacion_cid, "identidad"])].group_token)
    spectra, schema = read_panel_spectra(roster, hidden)
    by_key = {}
    for key, idx, row in spectra:
        by_key.setdefault(key, []).append((idx, row))
    assert set(by_key) == set(roster.identidad), "Panel member lacks a query under the frozen conditions"
    curators, queries, indices = [], [], {}
    for member in roster.itertuples(index=False):
        rows = by_key[member.identidad]
        mid = "R80_" + hashlib.sha256(f"R80|source-row|{rows[0][0]}".encode()).hexdigest()[:16]
        assert mid not in indices
        indices[mid] = [i for i, _ in rows]
        for i, (_, obs) in enumerate(rows):
            queries.append(dict(molecule_id=mid, spectrum_id=f"{mid}_{i:04d}", **obs))
        pos = [r for _, r in rows if r["adduct"] == "[M+H]+"]
        neg = [r for _, r in rows if r["adduct"] == "[M-H]-"]
        goodp = [r for r in pos if len(r["ms2_mzs"]) >= 5]
        goodn = [r for r in neg if len(r["ms2_mzs"]) >= 5]
        def energies(views):
            return {r["collision_energy_ev"][0] for r in views if r["collision_energy_orig_units"] == "eV"
                    and r["collision_energy_ev"] and len(r["collision_energy_ev"]) == 1}
        curators.append(dict(query=mid, key=member.identidad, source=member.biblioteca,
                             scaffold=member.esqueleto, known_prior_scaffold=member.comparte_esqueleto_r74_r78,
                             coconut=member.fuente_coconut, annotated_cid=member.anotacion_cid, n=len(rows),
                             pair=bool(pos and neg), pair5=bool(goodp and goodn),
                             pair5_same_ev=bool(energies(goodp) & energies(goodn))))
    curators = pd.DataFrame(curators).sort_values("query")
    assert (len(curators), curators.pair.sum(), curators.pair5.sum()) == (500, 187, 186)
    curators.to_csv(CACHE / "evaluation_only.csv", index=False, lineterminator="\n")
    queries.sort(key=lambda r: (r["molecule_id"], r["spectrum_id"]))
    query_path = CACHE / "queries.parquet"
    pq.write_table(pa.Table.from_pylist(queries, schema=schema), query_path, compression="zstd")
    assert pq.read_table(query_path).schema.names == schema.names
    assert all(name not in schema.names for name in ["normalized_smiles", "inchikey14", "molecular_formula"])
    save_json(CACHE / "query_rows.json", indices)
    def membership(part):
        return dict(groups=sorted(set(part.group_token)), keys=sorted(set(part.metric_key.dropna())),
                    raw=sorted(set(part.inchikey14)), smiles=sorted(set(part.normalized_smiles)))
    save_json(CACHE / "mask.json", dict(spectra=membership(hidden), train_only=membership(unsupported)))
    split = curators.groupby("source")
    manifest = dict(protocol=sha(HERE/"PROTOCOL.txt"), roster=sha(PANEL), train=sha(ROOT/"data/train.parquet"),
                    lookup=sha(IDENTITIES), query_rows=sha(CACHE/"query_rows.json"), mask=sha(CACHE/"mask.json"),
                    truth=sha(CACHE/"evaluation_only.csv"), queries=sha(query_path), spectra=len(queries),
                    identities=len(curators), source_groups=len(set(hidden.group_token)), scaffolds=curators.scaffold.nunique(),
                    unresolved_independent=int((~(curators.coconut | curators.annotated_cid)).sum()),
                    by_source=split[["n","pair","pair5","pair5_same_ev"]].sum().astype(int).to_dict(orient="index"))
    assert manifest["train"] == json.loads((EXP/"r79_v589_candidate_audit/fuentes.json").read_bytes())["sha256"]["data/train.parquet"]
    save_json(HERE/"panel.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
