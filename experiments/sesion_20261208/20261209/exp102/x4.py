"""EXP102 X-4: decompress the sealed pipeline payloads (read-only) and read the ExtLib NIST filter.

The flags live in plain text but the implementation is inside the lzma/base85 payloads, so the only way
to answer the rules question - does the overlay actually drop NIST-derived rows - is to decompress and
read. This only READS: it never rewrites the notebook, so the sha256 seal over the pipeline body stands.
"""
import base64
import json
import lzma
import re
from pathlib import Path

NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp98\kernels\arm1\casmi26-0532-iter17-frnet-exp19tail.ipynb')
OUT = Path(__file__).resolve().parent / 'sealed_src'
PAT = re.compile(r'extlib|source_library|nist|massbank|mona|gnps', re.I)
BLOB = re.compile(r"b85decode\('([^']+)'\)")


def main():
    OUT.mkdir(exist_ok=True)
    nb = json.loads(NB.read_text(encoding='utf-8'))
    found = 0
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', ''))
        for j, blob in enumerate(BLOB.findall(src)):
            try:
                text = lzma.decompress(base64.b85decode(blob)).decode('utf-8', 'replace')
            except Exception as e:
                print(f'cell {i} blob {j}: not lzma/b85 ({type(e).__name__})')
                continue
            found += 1
            p = OUT / f'cell{i:02d}_{j}.py'
            p.write_text(text, encoding='utf-8')
            hits = len(PAT.findall(text))
            print(f'cell {i:2d} blob {j}: {len(text):8d} chars -> {p.name} | library/NIST mentions {hits}')
    print(f'\n{found} payloads decompressed into {OUT}')


if __name__ == '__main__':
    main()
