"""Recheck only positive source rows; never canonicalize the negative cache."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def check_positives(root, here, freeze, positives, guard):
    """Keys are private (source,row); returns aggregate checks and private hash."""
    if not positives:
        return {'status': 'NOT_NEEDED_NO_POSITIVE_ROWS', 'positive_source_rows': 0,
                'original_texts_checked': 0, 'helper_calls': 0,
                'negative_rows_recanonicalized': 0}
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(root / 'tools'))
    from metric_key import metric_key
    from rdkit import __version__
    assert __version__ == freeze['rdkit'] == '2026.03.3'
    b3 = root / 'experiments/g0_remaining_catalogues_20261116'
    sys.path.insert(0, str(b3))
    from safe_metadata import read_restricted
    source_pins = {r['name']: r for r in freeze['sources']}
    by_source = defaultdict(list)
    for source, row in positives:
        by_source[source].append(row)
    detail = here / 'data/POSITIVE_CHECK.jsonl'
    assert not detail.exists(), 'Preserve positive audit'
    checked = 0

    def verify(source, row, value, stream):
        nonlocal checked
        guard()
        text = value.decode('utf-8') if isinstance(value, bytes) else value
        assert isinstance(text, str) and text
        record = positives[(source, row)]
        text_sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
        assert text_sha == record['smiles_sha256'], 'Positive original text hash'
        observed = metric_key(text)
        assert observed == record['metric_key'], 'Positive original metric key'
        stream.write(json.dumps({'source': source, 'row': row,
                                'original_text_sha256': text_sha,
                                'metric_equal': True}, separators=(',', ':')) + '\n')
        checked += 1

    with detail.open('x', encoding='utf-8') as stream:
        for source, wanted in by_source.items():
            guard()
            wanted.sort()
            path = root / source_pins[source]['path']
            if path.suffix == '.pkl':
                obj, _ = read_restricted(path)
                assert len(obj['smiles']) == source_pins[source]['rows']
                for row in wanted:
                    verify(source, row, obj['smiles'][row], stream)
                del obj
            else:
                parquet = pq.ParquetFile(path)
                assert parquet.metadata.num_rows == source_pins[source]['rows']
                cursor = 0
                pending = 0
                for rg in range(parquet.metadata.num_row_groups):
                    end = cursor + parquet.metadata.row_group(rg).num_rows
                    selected = []
                    while pending < len(wanted) and wanted[pending] < end:
                        assert wanted[pending] >= cursor
                        selected.append(wanted[pending])
                        pending += 1
                    if selected:
                        guard()
                        table = parquet.read_row_group(rg, columns=['smiles'], use_threads=False)
                        values = table.take(pa.array([r - cursor for r in selected], type=pa.int64()))
                        for row, value in zip(selected, values.column('smiles').to_pylist()):
                            verify(source, row, value, stream)
                        del table, values
                    cursor = end
                assert pending == len(wanted)
    assert checked == len(positives)
    with detail.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'status': 'PASS_EXACT_ORIGINAL_POSITIVES', 'positive_source_rows': checked,
            'original_texts_checked': checked, 'helper_calls': checked,
            'negative_rows_recanonicalized': 0, 'private_checks_sha256': digest,
            'scope': 'Positive rows only; no validation of negative chemistry.'}
