"""Run the built commit branch with real visible data under Windows."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
from shutil import copyfile
import subprocess
import sys

from build import HERE, MIST, NOTEBOOK, ROOT, digest


COMP = Path('C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/data')
VISIBLE = ROOT / 'baseline/kaggle_v1_outputs'
HISTORICAL = ROOT / 'exp01/data/ice'
ISDB = ROOT / 'exp01/competition_candidate/dataset/casmi_isdb_lotus_v5.npz'


class LocalProcesses:
    def run(self, command, **kwargs):
        if command[1:3] == ['-m', 'pip']:
            if '--no-index' not in command or '--no-deps' not in command:
                raise ValueError('Commit smoke did not request isolated offline wheels')
            return subprocess.CompletedProcess(command, 0)
        env = dict(kwargs.pop('env'), PYTHONPATH=str(ROOT/'exp11/site'))
        return subprocess.run(command, **kwargs, env=env)


def check():
    notebook = HERE / 'kernel' / (NOTEBOOK + '.ipynb')
    cell = json.loads(notebook.read_bytes())['cells'][-1]['source']
    definitions, marker, _ = cell.partition('\nif IS_RERUN and (not RUN_PIPELINE or not PIPELINE_DONE):')
    if not marker:
        raise ValueError('Missing commit entry point')
    scope = {}
    exec(compile(definitions, 'appended_notebook', 'exec'), scope)
    scope['_exp17_sys'] = SimpleNamespace(version_info=(3,13), executable=sys.executable)
    scope['_exp17_sub'] = LocalProcesses()
    with TemporaryDirectory(dir=HERE) as temp:
        work = Path(temp)
        for name in ('submission.csv','000-v66ag-proof.json'):
            copyfile(VISIBLE/name,work/name)
        before = digest(work/'submission.csv')
        wheel_name = 'rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl'
        dummy_wheel = work / wheel_name
        dummy_wheel.write_bytes(b'The Windows commit test uses the installed, pinned RDKit.')
        source_paths = [MIST/'dataset/casmi26_exp14_manifest.json', ISDB, HISTORICAL/'par_smiles.json', dummy_wheel]
        mount = SimpleNamespace(rglob=lambda name: [p for p in source_paths if p.name == name])
        scope['_exp17_overlay'](mount,work,COMP,False)
        receipt = json.loads((work/'exp17_consensus_receipt.json').read_bytes())
        if (receipt['status'] != 'commit_smoke' or receipt['encoded_queries'] <= 0
                or digest(work/'submission.csv') != before):
            raise AssertionError('Commit smoke skipped model inference or changed the visible CSV')
        receipt['visible_base_unchanged'] = True
        receipt['notebook_sha256'] = digest(notebook)
        receipt['environment'] = 'Windows execution of the packaged code and pinned local RDKit; simulated wheel selection'
    (HERE/'checks/commit_smoke.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    check()
