"""Cuenta instrumentos y exposicion de identidades en el archivo publico GNPS+MassSpecGym (Zenodo 20042904)
que R10 dejo en cache. Solo cabeceras MGF; no se leen picos ni modelos. Un hilo. Escribe counts_external_instruments.json.
Identidad aproximada por INCHIKEY[:14] crudo del registro (no clave metrica); sirve para contar instrumentos y
para una cota de exposicion a train, no para seleccionar un panel.
Uso: .venv\\Scripts\\python.exe -I research\\claude_parallel_r25_validation\\count_external_instruments.py
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import collections, io, json, re, sys, time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8"); pa.set_cpu_count(1)
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
path = next((ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache").glob("*.mgf.zst"))
T0 = time.monotonic()
train_ik = set(pq.read_table(ROOT / "data/train.parquet", columns=["inchikey14"], use_threads=False).column(0).to_pylist())
msg = set(json.load(open(ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json", encoding="utf-8"))["keys"])
print(f"[{time.monotonic()-T0:.0f}s] train ik14 {len(train_ik)} msg {len(msg)}", flush=True)

def family(s):
    t = s.lower()
    if "tims" in t: return "timstof"
    if "bruker" in t or "maxis" in t or "impact" in t: return "bruker_qtof_other"
    if "orbitrap" in t or "q exactive" in t or "qe" == t or "exploris" in t or "lumos" in t or "fusion" in t: return "orbitrap"
    if "tof" in t: return "qtof_other"
    if "ft" in t or "icr" in t: return "fticr"
    if "quadrupole" in t or "qqq" in t or "ion trap" in t or "it" == t: return "lowres"
    return "otro_o_vacio" if not t else "otro"

counts = collections.Counter(); ident = collections.defaultdict(set); raw_tims = collections.Counter(); src_fam = collections.Counter()
n = 0; rec = {}
with io.TextIOWrapper(pa.CompressedInputStream(pa.OSFile(str(path), "rb"), "zstd"), encoding="utf-8") as f:
    for line in f:
        c = line[:1]
        if c.isdigit() or c == " ":
            continue
        if line.startswith("BEGIN IONS"):
            rec = {}
        elif line.startswith("END IONS"):
            n += 1
            inst = rec.get("SOURCE_INSTRUMENT", rec.get("INSTRUMENT", rec.get("INSTRUMENT_TYPE", "")))
            fam = family(inst); ik = rec.get("INCHIKEY", "")[:14]; src = rec.get("SOURCE", rec.get("PROVENANCE", rec.get("LIBRARY", "")))[:40]
            in_train = ik in train_ik; in_msg = ik in msg
            counts[(fam, "in_train" if in_train else "not_in_train", "in_msg" if in_msg else "not_in_msg")] += 1
            src_fam[(src, fam)] += 1
            if ik: ident[(fam, in_train, in_msg)].add(ik)
            if fam == "timstof": raw_tims[inst] += 1
            if n % 100000 == 0: print(f"[{time.monotonic()-T0:.0f}s] registros {n}", flush=True)
        elif "=" in line:
            k, v = line.split("=", 1); rec[k.strip().upper()] = v.strip()
out = dict(records=n, file=path.name, seconds=round(time.monotonic() - T0, 1),
           identity_note="INCHIKEY[:14] crudo del registro; aproximacion a la clave metrica",
           records_by_family_train_msg={" | ".join(k): v for k, v in sorted(counts.items())},
           identities_by_family_train_msg={f"{k[0]} | {'in_train' if k[1] else 'not_in_train'} | {'in_msg' if k[2] else 'not_in_msg'}": len(v) for k, v in sorted(ident.items())},
           timstof_raw_instrument_strings=dict(raw_tims.most_common(15)),
           source_by_family={" | ".join(k): v for k, v in sorted(src_fam.items())})
(OUT / "counts_external_instruments.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("records", "identities_by_family_train_msg", "timstof_raw_instrument_strings")}, indent=1, ensure_ascii=False))
print(f"[{time.monotonic()-T0:.0f}s] listo", flush=True)
