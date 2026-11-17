"""E06-P0 header-only provenance census; no spectral scoring or training."""
from __future__ import annotations
import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
import collections
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/g0_novelty_20261116'))
from inventory_sources import windows_cpu_affinity, peak_working_set_bytes
import pyarrow as pa
import pyarrow.parquet as pq

ARCHIVE = ROOT/'data/external/massbank202611_census/MassBank-data-2026.11.zip'
METADATA = ARCHIVE.parent/'curator_metadata.parquet'
EXPECTED_SHA = '4e755a67608d86a5be13ade32da4d388da8c1380ee5f53556777bb8d6639766b'
FIELDS = {
    'AC$INSTRUMENT: ': 'instrument',
    'AC$INSTRUMENT_TYPE: ': 'instrument_type',
    'AC$MASS_SPECTROMETRY: ION_MODE ': 'mode',
    'AC$MASS_SPECTROMETRY: COLLISION_ENERGY ': 'energy',
    'AC$MASS_SPECTROMETRY: DATE ': 'analysis_date',
    'MS$FOCUSED_ION: PRECURSOR_TYPE ': 'adduct',
    'SP$SAMPLE: ': 'sample_material',
}
PATTERNS = {
    'replicate_or_repeat': re.compile(r'\b(?:replicat\w*|repeat\w*)\b', re.I),
    'injection': re.compile(r'\binject\w*\b', re.I),
    'rawfile_or_filename': re.compile(r'\b(?:raw[ _-]*file\w*|file[ _-]*name\w*|acquisition[ _-]*file\w*)\b', re.I),
    'scan_identifier': re.compile(r'\bscan[ _-]*(?:id|number|no\.?|index)\b', re.I),
    'merged_or_averaged': re.compile(r'\b(?:merg\w*|composite|averaged)\b', re.I),
    'reprocessed': re.compile(r'\b(?:reanalys\w*|reanalyz\w*|reprocess\w*)\b', re.I),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def parse_header(stream):
    fields, provenance, header = {}, [], []
    for raw in stream:
        line = raw.decode('utf-8', errors='replace').rstrip('\r\n')
        if line.startswith('PK$'):
            break
        header.append(raw)
        for prefix, key in FIELDS.items():
            if line.startswith(prefix):
                fields.setdefault(key, []).append(line[len(prefix):].strip())
        if line.startswith(('COMMENT:', 'MS$DATA_PROCESSING:', 'SP$', 'AC$MASS_SPECTROMETRY: DATE ')):
            provenance.append(line)
    hits = {key: [line for line in provenance if pattern.search(line)] for key, pattern in PATTERNS.items()}
    return fields, {key: values for key, values in hits.items() if values}, b''.join(header)


def check_parser():
    fields, hits, header = parse_header(io.BytesIO(b'PUBLICATION: replicate in title\nSP$SAMPLE: Liver extracts\nPK$ANNOTATION: replicate fake\nCOMMENT: raw file fake\n'))
    assert fields == {'sample_material': ['Liver extracts']} and not hits
    assert b'PK$' not in header and b'fake' not in header
    _, hits, _ = parse_header(io.BytesIO(b'COMMENT: [Merging] ABC\nCOMMENT: repeated injection; raw file run1.raw\nPK$PEAK: m/z\n'))
    assert set(hits) == {'merged_or_averaged', 'replicate_or_repeat', 'injection', 'rawfile_or_filename'}


def main():
    cpu, wall = time.process_time(), time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    out = HERE/'summary.json'
    private = HERE/'data'
    if out.exists() or private.exists():
        raise FileExistsError('Preserve completed census; do not overwrite.')
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    check_parser()
    assert ARCHIVE.stat().st_size == 249795019
    assert sha(ARCHIVE) == EXPECTED_SHA
    private.mkdir()
    source = pq.read_table(METADATA, columns=['record_path', 'raw_inchikey', 'source', 'preliminary_metadata_usable']).to_pylist()
    assert len(source) == 144947
    counts = collections.Counter()
    fields_count = {'all': collections.Counter(), 'eligible': collections.Counter()}
    hits_count = {'all': collections.Counter(), 'eligible': collections.Counter()}
    sources = collections.defaultdict(collections.Counter)
    groups = {}
    digest = hashlib.sha256()
    peak_rss = 0
    with zipfile.ZipFile(ARCHIVE) as archive, (private/'provenance_hits.jsonl').open('w', encoding='utf-8', newline='\n') as hit_file:
        for index, row in enumerate(source):
            if index % 512 == 0:
                peak_rss = max(peak_rss, peak_working_set_bytes())
                assert time.process_time()-cpu < 180 and time.monotonic()-wall < 600
                assert peak_rss < 1900*1024**2
                assert hit_file.tell() < 100*1024**2
            with archive.open(row['record_path']) as stream:
                fields, hits, header = parse_header(stream)
            digest.update(row['record_path'].encode()); digest.update(b'\0'); digest.update(header)
            eligible = bool(row['preliminary_metadata_usable'])
            scopes = ['all', 'eligible'] if eligible else ['all']
            for scope in scopes:
                counts[scope+'_records'] += 1
                fields_count[scope].update(key for key, values in fields.items() if any(values))
                hits_count[scope].update(hits.keys())
            if eligible:
                sources[row['source']]['eligible_records'] += 1
                sources[row['source']].update('text_'+key for key in hits)
                values = [row['raw_inchikey'], row['source']]+[' | '.join(fields.get(key, [])) for key in ('instrument','mode','adduct','energy')]
                if all(values):
                    group = groups.setdefault(tuple(values), {'n': 0, 'hits': set(), 'dates': set(), 'source': row['source']})
                    group['n'] += 1
                    group['hits'].update(hits)
                    group['dates'].update(fields.get('analysis_date', []))
                    counts['eligible_complete_grouping_records'] += 1
                else:
                    counts['eligible_missing_grouping_metadata'] += 1
            if hits:
                hit_file.write(json.dumps({'record_path': row['record_path'], 'source': row['source'], 'eligible': eligible, 'hits': hits}, ensure_ascii=False)+'\n')
    group_counts = collections.Counter()
    for group in groups.values():
        group_counts['complete_condition_groups'] += 1
        if group['n'] >= 2:
            group_counts['multi_record_groups'] += 1
            group_counts['records_in_multi_record_groups'] += group['n']
            sources[group['source']]['multi_record_groups'] += 1
            group_counts.update('multi_group_text_'+key for key in group['hits'])
            if len(group['dates']) >= 2:
                group_counts['multi_groups_two_or_more_analysis_dates'] += 1
            if not group['hits']:
                group_counts['multi_groups_no_tracked_provenance_terms'] += 1
    peak_rss = max(peak_rss, peak_working_set_bytes())
    result = dict(status='COMPLETE_METADATA_CENSUS', started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
        sources_sha256={'archive': EXPECTED_SHA, 'metadata': sha(METADATA), 'protocol': sha(HERE/'PROTOCOL.txt'), 'code': sha(Path(__file__))},
        header_stream_sha256=digest.hexdigest(), counts=dict(counts), fields_present={k:dict(v) for k,v in fields_count.items()},
        textual_provenance_hits={k:dict(v) for k,v in hits_count.items()}, groups=dict(group_counts), by_source={k:dict(v) for k,v in sorted(sources.items())},
        resources=dict(cpu_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall, peak_rss_mib=peak_rss/1024**2, affinity=affinity, gpu=False, rental_cost_usd=0),
        parser_tests='PASS', interpretation='Groups/text are leads, not verified independent replicates. No peak parsing, detection frequencies, new evaluation labels or model training.',
        eligibility_is_preliminary=True, independent_replication_certified=False, new_panel_created=False)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status':result['status'],'counts':result['counts'],'groups':result['groups'],'resources':result['resources']}), flush=True)


if __name__ == '__main__':
    main()
