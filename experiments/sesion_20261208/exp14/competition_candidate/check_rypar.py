"""Verify end-to-end Rypar parity without reading panel labels."""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from build import HERE, ROOT, SOURCE_NAME, MODEL_NAME, digest, write_json


def check(device):
    replay = ROOT / 'exp03/base531/results'
    base_path = replay / 'replay_ranked.csv'
    vt = replay / 'vt_lists.json'
    query = ROOT / 'exp03/panel/blind/casmi_blind_panel.parquet'
    frozen_out = ROOT / 'exp14/rypar'
    proposal_path = frozen_out / 'proposals.parquet'
    freeze = json.loads((frozen_out / 'freeze.json').read_bytes())
    for path in (base_path, vt, query, proposal_path):
        name = 'proposals' if path == proposal_path else str(path.relative_to(ROOT))
        if digest(path) != freeze[name]:
            raise ValueError(f'Changed freeze member: {path.name}')

    dataset = HERE / 'dataset'
    model = dataset / MODEL_NAME
    manifest = json.loads((dataset / 'casmi26_exp14_manifest.json').read_bytes())
    for name, expected_hash in manifest['mounted_sha256'].items():
        if digest(dataset / name) != expected_hash:
            raise ValueError(f'Changed mount member: {name}')
    with TemporaryDirectory(dir=HERE) as folder:
        stage = Path(folder)
        with ZipFile(dataset / SOURCE_NAME) as source:
            assert sorted(source.namelist()) == sorted(manifest['source_sha256'])
            source.extractall(stage)
        for name, expected_hash in manifest['source_sha256'].items():
            assert digest(stage / name) == expected_hash
        sys.path.insert(0, str(stage))
        from metric_key import metric_key
        key = lru_cache(maxsize=25000)(metric_key)

        final = stage / 'submission.csv'
        receipt = stage / 'receipt.json'
        proposals = stage / 'proposals.csv'
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'exp11/site'), PYTHONNOUSERSITE='1')
        cmd = [sys.executable, '-B', str(stage / 'run_exp14.py'), '--query', str(query),
               '--base', str(base_path), '--vt', str(vt), '--checkpoint', str(model),
               '--output', str(final), '--receipt', str(receipt), '--proposals', str(proposals),
               '--device', device]
        subprocess.run(cmd, env=env, check=True)
        expected_proposals = pd.read_parquet(proposal_path)
        expected_proposals = expected_proposals[expected_proposals.arm.eq('real')]
        expected = expected_proposals.to_csv(index=False, lineterminator='\n').encode('utf-8')
        assert proposals.read_bytes() == expected, 'Frozen real proposals differ'

        expected_raw = pd.read_csv(base_path, dtype=str, keep_default_na=False)
        for row in expected_proposals.itertuples(index=False):
            index = expected_raw.index[expected_raw.molecule_id.eq(row.molecule_id)].item()
            incumbent = [s for s in expected_raw.at[index, 'smiles'].split(';') if s.strip()]
            incumbent = incumbent[:24]
            incumbent.insert(4, row.smiles)
            expected_raw.at[index, 'smiles'] = ';'.join(incumbent)
        assert final.read_bytes() == expected_raw.to_csv(index=False, lineterminator='\n').encode('utf-8')
        final_frame = pd.read_csv(final, dtype=str, keep_default_na=False).set_index('molecule_id')
        changed_ids = expected_proposals.molecule_id.tolist()
        candidate_keys = final_frame.loc[changed_ids, 'smiles'].map(
            lambda entry: ';'.join(key(s.strip()) or '' for s in entry.split(';') if s.strip()))
        scored = pd.read_csv(frozen_out / 'paired.csv', usecols=['molecule_id', 'arm', 'rule', 'final_keys'],
                             dtype=str, keep_default_na=False)
        expected_keys = scored[(scored.arm == 'real') & (scored.rule == 'fifth')].set_index('molecule_id').final_keys
        pd.testing.assert_series_equal(candidate_keys.sort_index(), expected_keys.loc[changed_ids].sort_index(),
                                       check_names=False)
        assert final_frame.smiles.str.split(';').str.len().le(25).all()
        stats = json.loads(receipt.read_bytes())
        negative = stage / 'corrupt.ckpt'
        negative.write_bytes(b'foreign checkpoint')
        bad = cmd.copy()
        bad[bad.index('--checkpoint') + 1] = str(negative)
        rerun = subprocess.run(bad, env=env, capture_output=True)
        assert rerun.returncode and b'Expected pinned public checkpoint' in rerun.stderr
        assert digest(final) == stats['output_sha256']
        stats.update(byte_identical_proposals=True, byte_identical_raw_csv=True,
                     identical_canonical_changed_lists=len(changed_ids), rejected_foreign_weights=True,
                     expected_proposals_sha256=digest(proposals),
                     reference_proposals_parquet_sha256=digest(proposal_path),
                     unchanged_lists=len(final_frame) - len(expected_proposals))
    write_json(HERE / ('rypar_parity_' + device.replace(':', '_') + '.json'), stats)


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
