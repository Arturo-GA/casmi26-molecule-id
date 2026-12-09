"""Build a sharded, query-independent catalogue of two-site substitutions in natural products."""
import argparse
import binascii
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp16'))
from squares import digest, placements, smoke

SOURCE = ROOT / 'research_wide/catalogue_inputs/natural_products.parquet'
OUT = HERE / 'index'
BUCKETS = 32
STEP = 512
SCHEMA = pa.schema([('core', pa.string()), ('x', pa.string()), ('y', pa.string()), ('sid', pa.int32())])


@lru_cache(maxsize=1)
def source():
    table = pd.read_parquet(SOURCE, columns=['smiles', 'n_heavy', 'scorer_key'])
    return table[table.n_heavy.between(8, 80)].reset_index(drop=True)


def build(chunk):
    folder = OUT / f'{chunk:04}'
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / 'receipt.json'
    if final.is_file():
        data = json.loads(final.read_bytes())
        if all(digest(folder / name) == expected for name, expected in data['files'].items()):
            return chunk, data['eligible'], data['cuts']
        raise ValueError(f'Changed index chunk {chunk}')
    table = source().iloc[chunk*STEP:(chunk+1)*STEP]
    seeds, data = [], [[] for _ in range(BUCKETS)]
    with rdBase.BlockLogs():
        for sid, row in table.iterrows():
            mol = Chem.MolFromSmiles(row.smiles)
            if (mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol)
                    or any(a.GetNumRadicalElectrons() or a.GetIsotope() or a.GetAtomMapNum() for a in mol.GetAtoms())):
                continue
            Chem.RemoveStereochemistry(mol)
            s = Chem.MolToSmiles(mol)
            seeds.append((sid, s, Descriptors.ExactMolWt(mol)))
            for core, x, y in placements(s):
                bucket = binascii.crc32(core.encode()) % BUCKETS
                data[bucket].append((core, x, y, sid))
    files = {}
    for bucket, rows in enumerate(data):
        if rows:
            name = f'{bucket:02}.parquet'
            table = pa.Table.from_arrays([pa.array(c, type=f.type) for c, f in zip(zip(*rows), SCHEMA, strict=True)],
                                         schema=SCHEMA)
            pq.write_table(table, folder / name, compression='zstd')
            files[name] = digest(folder / name)
    ref = folder / 'seeds.parquet'
    pd.DataFrame(seeds, columns=['sid', 'smiles', 'mass']).to_parquet(ref, index=False)
    files[ref.name] = digest(ref)
    report = dict(eligible=len(seeds), cuts=sum(map(len, data)), files=files)
    temp = final.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2))
    os.replace(temp, final)
    return chunk, report['eligible'], report['cuts']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    smoke()
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / 'research_wide/ciead/trace_manifest.json').read_bytes())
    table_sha = digest(SOURCE)
    if table_sha not in json.dumps(manifest['catalogues']['natural_products.parquet']
                                  if 'catalogues' in manifest else manifest):
        raise ValueError('Source SHA missing from earlier audit')
    frames = source()
    chunks = (len(frames) + STEP - 1) // STEP
    fixed = dict(source=table_sha, code=digest(Path(__file__)), chemistry=digest(ROOT / 'exp16/squares.py'),
                 protocol=digest(HERE / 'PROTOCOL.md'), eligible_size=len(frames), chunks=chunks, buckets=BUCKETS)
    header = OUT / 'manifest.json'
    if header.exists() and json.loads(header.read_bytes()) != fixed:
        raise ValueError('Prior index has a different source or method')
    header.write_text(json.dumps(fixed, indent=2))
    print('Structures after size restriction:', len(frames), 'chunks:', chunks, flush=True)
    total_seeds = total_cuts = 0
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        for i, n, cuts in executor.map(build, range(chunks)):
            total_seeds += n
            total_cuts += cuts
            if i % 10 == 0 or i+1 == chunks:
                print(i+1, '/', chunks, 'structures', total_seeds, 'two-site placements', total_cuts, flush=True)
    (OUT / 'complete.json').write_text(json.dumps(dict(manifest_sha=digest(header), chunks=chunks,
                                                      structures=total_seeds, placements=total_cuts), indent=2))


if __name__ == '__main__':
    main()
