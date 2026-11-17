"""E06-P1: all date-diverse metadata groups; no spectrum parsing."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import zipfile
from census import ARCHIVE, METADATA, HERE, ROOT, parse_header, sha, windows_cpu_affinity, peak_working_set_bytes, pa, pq


def main():
    wall, cpu = time.monotonic(), time.process_time()
    result_path = HERE/'dated_groups_summary.json'
    private_path = HERE/'data/dated_groups.json'
    assert not result_path.exists() and not private_path.exists()
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    previous = json.loads((HERE/'summary.json').read_text(encoding='utf-8'))
    assert sha(METADATA) == previous['sources_sha256']['metadata']
    rows = pq.read_table(METADATA, columns=['record_path','raw_inchikey','source','preliminary_metadata_usable']).to_pylist()
    groups = defaultdict(lambda: {'dates': set(), 'paths': []})
    peak = 0
    with zipfile.ZipFile(ARCHIVE) as archive:
        for index, row in enumerate(rows):
            if not row['preliminary_metadata_usable']:
                continue
            if index % 256 == 0:
                peak = max(peak, peak_working_set_bytes())
                assert peak < 1900*1024**2 and time.process_time()-cpu < 180 and time.monotonic()-wall < 600
            with archive.open(row['record_path']) as stream:
                fields, _, _ = parse_header(stream)
            key = tuple([row['raw_inchikey'], row['source']]+[' | '.join(fields.get(k, [])) for k in ('instrument','mode','adduct','energy')])
            if all(key):
                groups[key]['dates'].update(fields.get('analysis_date', []))
                groups[key]['paths'].append(row['record_path'])
        selected = [(key, group) for key, group in groups.items() if len(group['dates']) >= 2]
        assert len(selected) == previous['groups']['multi_groups_two_or_more_analysis_dates'] == 9
        curated, aggregate = [], []
        for index, (key, group) in enumerate(sorted(selected)):
            records = []
            for path in group['paths']:
                with archive.open(path) as stream:
                    fields, hits, header = parse_header(stream)
                selected_lines = [line for line in header.decode('utf-8', errors='replace').splitlines() if line.startswith(('COMMENT:', 'PUBLICATION:', 'SP$', 'AC$', 'MS$DATA_PROCESSING:'))]
                assert all(not line.startswith('PK$') for line in selected_lines)
                records.append({'record_path':path,'fields':fields,'provenance_hits':hits,'provenance_lines':selected_lines})
            curated.append({'group_index':index,'group_key':key,'dates':sorted(group['dates']),'records':records})
            aggregate.append({'group_index':index,'source':key[1],'instrument':key[2],'mode':key[3],'adduct':key[4],'energy_text':key[5],'n_records':len(records),'dates':sorted(group['dates']),
                'publication_variants':len({line for r in records for line in r['provenance_lines'] if line.startswith('PUBLICATION:')})})
    private_path.write_text(json.dumps(curated,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert private_path.stat().st_size<10*1024**2
    result={'status':'COMPLETE_METADATA_EXTRACTION_NOT_INDEPENDENCE_CERTIFICATION','checked_utc':datetime.now(timezone.utc).isoformat(),
        'p0_summary_sha256':sha(HERE/'summary.json'),'protocol_sha256':sha(HERE/'DATED_GROUPS_PROTOCOL.txt'),'code_sha256':sha(Path(__file__)),
        'helper_parser_sha256':sha(HERE/'census.py'),'curator_rows_sha256':sha(private_path),'groups':aggregate,
        'resources':{'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.monotonic()-wall,'peak_rss_mib':max(peak,peak_working_set_bytes())/1024**2,'affinity':affinity,'gpu':False,'rental_cost_usd':0},
        'independent_replicates_certified':False,'peaks_read':False,'model_trained':False}
    result_path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
