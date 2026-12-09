"""Inventory pinned .531 mounts and current public assets outside the input receipt."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
import json
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HISTORICAL = Path('C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id')
MOUNTS = ROOT / 'exp07/base531/results/v43_mounted_input_hashes.json'
HEAD_TAIL = 4 * 1024 * 1024
STREAM_SAMPLE_RATE = 8003394


def signature(path, full):
    with path.open('rb') as file:
        if full:
            return file_digest(file, 'sha256').hexdigest()
        first = file.read(HEAD_TAIL)
        file.seek(-HEAD_TAIL, 2)
        return sha256(first + file.read()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_local(item, candidates):
    want = item['sha256'] if item['full'] else item['sha256_head_tail']
    for path in candidates:
        if path.stat().st_size == item['bytes'] and signature(path, item['full']) == want:
            return str(path)
    return None


def public_inventory(dataset):
    output = subprocess.run(
        [sys.executable, '-B', '-m', 'kaggle', 'datasets', 'files', '--format', 'json',
         '--page-size', '200', dataset], encoding='utf-8', errors='replace',
        capture_output=True, timeout=30,
    )
    try:
        files, end = json.JSONDecoder().raw_decode(output.stdout.lstrip())
        if output.returncode != 0 or not isinstance(files, list):
            raise ValueError('Expected JSON listing')
    except ValueError:
        return dataset, {'error': (output.stderr or output.stdout).strip()[:500]}
    trailing = output.stdout.lstrip()[end:].strip()
    return dataset, {'files_listed': len(files), 'listed_bytes': sum(f['size'] for f in files),
                     'may_have_more_pages': len(files) == 200 or bool(trailing), 'files': files}


def run():
    basenames = {}
    for base in (ROOT / 'baseline/fpnet_assets', ROOT / 'research_wide/catalogue_inputs',
                 ROOT / 'research_wide/vt_post_e160', HISTORICAL / 'data'):
        for path in base.rglob('*'):
            if path.is_file():
                basenames.setdefault(path.name, []).append(path)
    mount_groups = Counter()
    local_groups = Counter()
    remote_unique = {}
    mount_records = []
    unused_fingerprint_blocks = 0
    for item in read(MOUNTS):
        parts = item['path'].split('/')
        group = '/'.join(parts[4:6]) if parts[3] == 'datasets' else parts[3]
        if group.startswith('jarturo/') or group == 'private_panel':
            continue  # Myco query and sample files are replaced by the MFSA blind input.
        name = parts[-1]
        size = item['bytes']
        mount_groups[group] += size
        local = verify_local(item, basenames.get(name, []))
        unused = bool(group.endswith('/casmi26-pubchem-popularity-prior')
                      and re.fullmatch(r'fingerprints-\d+\.bin', name))
        if local:
            local_groups[group] += size
        if unused:
            unused_fingerprint_blocks += size
        if not local and not unused:
            sig = item.get('sha256') or item.get('sha256_head_tail')
            remote_unique.setdefault((size, sig), item['path'])
        mount_records.append({**item, 'dataset': group, 'verified_local': local,
                              'unused_recomputed_pubchem_fingerprint_block': unused})
    metadata = read(HERE / 'kernel/kernel-metadata.json')
    extra = [ds for ds in metadata['dataset_sources'] if ds not in mount_groups and not ds.startswith('jarturo/')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        listing = dict(pool.map(public_inventory, extra))
    extra_bytes = sum(v.get('listed_bytes', 0) for v in listing.values())
    mount_bytes = sum(k[0] for k in remote_unique)
    audit = {'upstream_notebook_sha256': signature(ROOT / 'baseline/kaggle_v1/casmi26-lb-0-531-neural-rank-1-swap.ipynb', True),
             'mfsa_notebook_sha256': signature(HERE / 'kernel/private_replay.ipynb', True),
             'mounted_receipt_sha256': signature(MOUNTS, True),
             'mounted_assets_bytes_before_dedup': sum(mount_groups.values()), 'mounted_groups_bytes': dict(mount_groups),
             'mounted_assets_verified_locally_bytes': sum(local_groups.values()),
             'mounted_assets_verified_local_groups': dict(local_groups),
             'unused_recomputed_pubchem_fingerprint_block_bytes': unused_fingerprint_blocks,
             'deduplicated_unrecovered_mounted_asset_envelope_bytes': mount_bytes,
             'extra_unpinned_public_listed_bytes': extra_bytes,
             'estimated_minutes_on_measured_single_range_rate': (mount_bytes + extra_bytes) / (60 * STREAM_SAMPLE_RATE),
             'measured_range_bytes_per_second': STREAM_SAMPLE_RATE,
             'mounted_files': mount_records, 'public_mounts_outside_pinned_receipt': listing,
             'kernel_sources_outside_pinned_receipt': metadata['kernel_sources']}
    (HERE / 'local_inventory.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print({key: val for key, val in audit.items() if key not in ('mounted_files', 'public_mounts_outside_pinned_receipt')})
    print({key: (val.get('listed_bytes'), val.get('may_have_more_pages'), val.get('error'))
           for key, val in listing.items()})


if __name__ == '__main__':
    run()
