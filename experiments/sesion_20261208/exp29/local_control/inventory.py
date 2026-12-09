"""Document the local availability of inputs required by the archived .531 cells."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess

from full1_pool import HERE, MFSA, ROOT, read, save, sha256


MOUNT = ROOT / 'exp03/base531/results/v43_mounted_input_hashes.json'
STAGES = {
    'E1': ('pool_fp.npy', 'pool_frag_mass.npy', 'pool_frag_off.npy', 'train_fp_sel.npy', 'fe_A.pt', 'fe_B.pt',
           'fe_D.pt', 'ranker_v4b.pkl'),
    'E2': ('fp_single_s2.pt', 'fp_merged_m1.pt', 'rank_train.npz', 'sim_rank_rows_nofp.npz', 'coco_fp.npy'),
    'PubChem': ('pc_off.npy', 'pc_smiles.npy', 'fpnet_fold0.pt', 'pc_lsid.npy', 'pc_lpmid.npy', 'pc_lsynonyms.npy',
                'pc_lotus_refs.npy'),
    'VT': ('vt_tfmask.npy', 'vt_mass.npy', 'vt_off.npy', 'vt_smiles.npy', 'vt_lp_e1.npy', 'vt_pid.npy'),
    'ICE_GL': ('glacier.pt',),
    'neural_overlays': ('final_model.pt',),
}


def local_copies(repo, filenames):
    argv = ['rg', '--files', '--hidden', '--no-ignore', '-g', '!**/.git/**']
    for name in sorted(filenames):
        argv.extend(['-g', name])
    result = subprocess.run([*argv, str(ROOT), str(repo)], check=False, capture_output=True, text=True)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    found = defaultdict(list)
    for line in result.stdout.splitlines():
        path = Path(line)
        found[path.name.casefold()].append({'path': str(path), 'bytes': path.stat().st_size})
    return found


def run(repo):
    rows = read(MOUNT)
    by_name = defaultdict(list)
    for mount in rows:
        by_name[mount['path'].rsplit('/', 1)[-1]].append(mount)
    filenames = {name for names in STAGES.values() for name in names} | {f'fingerprints-{i:03}.bin' for i in range(12)}
    files = local_copies(repo, filenames)
    stages = {}
    for stage, names in STAGES.items():
        stages[stage] = {name: {'local_file_matches': files.get(name.casefold(), []), 'recorded_mounts': by_name[name]}
                         for name in names}
    blocks = [r for r in rows if r['path'].split('/')[-1].startswith('fingerprints-') and r['path'].endswith('.bin')]
    assert len(blocks) == 12
    notebook = MFSA / 'replay/kernel/private_replay.ipynb'
    preflight = read(MFSA / 'replay/preflight.json')
    assert sha256(notebook) == preflight['files']['kernel/private_replay.ipynb']
    observations = {'workspace': str(ROOT), 'read_only_historical_repository': str(repo), 'by_stage': stages,
                    'manifest': {'sha256': sha256(MOUNT), 'rows': len(rows), 'bytes_in_record': sum(r['bytes'] for r in rows)},
                    'pubchem_fp_blocks': {'count': len(blocks), 'bytes': sum(r['bytes'] for r in blocks),
                                          'locally_named_files': sum(len(files.get(Path(r['path']).name, [])) for r in blocks)},
                    'sealed_mfsa_replay_notebook_sha256': sha256(notebook), 'measured_0531_replay_on_mfsa': False,
                    'notes': ['A named local file match is only an inventory lead, not byte-verified stage parity.',
                              'The frozen probe_one code regenerates its ECFP4/full fingerprints on the retrieved mass window. '
                              'The twelve mounted PubChem fingerprint blocks are not counted as necessary downloads.',
                              'Some later-overlay assets are outside the v43 input receipt. Blank mount entries do not mean their branch was disabled.',
                              'Manifest bytes are not a download estimate, as aliases and resources outside this specific run can be present.']}
    save(HERE / 'local_inputs.json', observations)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    run(parser.parse_args().repo)
