"""Combine the MFSA blind panel (exp29) and the Myco extension (exp83) into one blind upload,
so a single 0.531 replay kernel covers both (Kaggle allows only 2 GPU sessions at once)."""
import hashlib, json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
parts = {'mfsa': ROOT/'exp29/blind', 'mycoext': ROOT/'exp83/panel/blind'}
tables, counts = [], {}
for name, folder in parts.items():
    man = json.loads((folder/'blind_manifest.json').read_text(encoding='utf-8'))
    p = folder/'casmi_blind_panel.parquet'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == man['sha256'], name
    t = pq.read_table(p).replace_schema_metadata(None)
    tables.append(t); counts[name] = dict(molecules=man['molecules'], spectra=man['spectra'], sha256=man['sha256'])
schema = tables[0].schema
t = pa.concat_tables([x.cast(schema) for x in tables])
ids = t.column('molecule_id').to_pylist()
assert len(set(t.column('spectrum_id').to_pylist())) == t.num_rows
out = ROOT/'exp83/replay/upload'; out.mkdir(parents=True, exist_ok=True)
dest = out/'casmi_blind_panel.parquet'
pq.write_table(t, dest, compression='zstd')
manifest = dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), molecules=len(set(ids)), spectra=t.num_rows)
(out/'blind_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
(ROOT/'exp83/replay/parts.json').write_text(json.dumps(counts, indent=2) + '\n', encoding='utf-8')
print(manifest, counts)
