"""Paths, inputs and stable identifiers for R94."""
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
WORK = ROOT/".cache/r94_external"
RESULTS = HERE/"results"
MOUNTS = ROOT/".cache/r80_polarity/recovery_v1/mounts"
MB = MOUNTS/"casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
HATA = MOUNTS/"casmi26-extlib"
LOOKUP = EXP/"r70_parent_feasibility_census/upload/reference_identity_lookup.parquet"
STRUCT = EXP/"r27_fragment_presence_student/sources/structures.parquet"
NOTEBOOK = next((ROOT/"research/r74_v589_audit/upstream").glob("*.ipynb"))
TRAIN = ROOT/"data/train.parquet"
WORK.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def encode(tag, value):
    return hashlib.sha256(f"R94|{tag}|{value}".encode()).hexdigest()


def save(path, value):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def massbank_rows():
    """Primary bank. Institutions and analyser types are available for each spectrum."""
    cols=["spectrum_id","source_institution","source","instrument_type","ms_type","adduct","ion_mode",
          "exact_mass","smiles","inchikey","formula","is_casmi_subset","num_peaks"]
    m=pd.read_parquet(MB,columns=cols)
    lab=m.source_institution.fillna("").str.strip()
    ft=m.instrument_type.fillna("").str.contains("orbitrap|QFT|ITFT|FTICR|FT-ICR|ESI-FT",case=False,regex=True)
    correct_ion=(m.adduct.eq("[M+H]+")&m.ion_mode.str.upper().eq("POSITIVE")) | (m.adduct.eq("[M-H]-")&m.ion_mode.str.upper().eq("NEGATIVE"))
    ok=(~m.is_casmi_subset.astype(bool)&m.source.eq("MassBank")&m.ms_type.eq("MS2")&correct_ion&ft&
        lab.ne("")&~lab.str.contains("RIKEN|ReSpect|CASMI|Enveda",case=False,regex=True)&m.smiles.notna()&
        m.exact_mass.gt(0)&m.num_peaks.ge(3))
    m=m[ok].copy()
    m["raw"]=m.inchikey.str[:14]
    m["sign"]=m.ion_mode.str.upper().map({"POSITIVE":1,"NEGATIVE":-1})
    return m
