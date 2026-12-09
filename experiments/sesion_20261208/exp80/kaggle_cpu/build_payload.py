"""Snapshot Exp80's CPU inputs without shipping public MGF caches or credentials."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE/'input/payload.zip'
MODULES = (
    'exp80/run.py','exp80/report.py','exp70/cohort.py','exp70/download.py','exp70/rank_panel.py',
    'exp68/fetch.py','exp68/head.py','exp68/rank_compared.py','exp62/challenge.py','exp62/rank.py',
    'exp61/prepare.py','exp61/rank_atlas.py','exp61/atlas/fetch_atlas.py','exp55/score.py','exp55/generate.py',
    'exp03/evaluate_rescues.py','exp09/runtime/metric_key.py','exp09/runtime/sim_core.py',
    'baseline/score_fpnet.py',
    *('baseline/fpnet_assets/casmi26-v4b-models/code/casmi/'+name for name in ('chem.py','fpnet.py','spectra.py')),
)
DATA = (
    'exp80/PROTOCOL.md','exp80/cohort_freeze.json','exp64/blind.json','exp64/freeze.json',
    'exp61/cohort.json','exp62/cohort.json','exp70/cohort.json','exp75/cohort_freeze.json',
    'exp53/competition_candidate/native/prediction_freeze.json',
)
PANEL_ROOTS = {'rypar':'exp03/panel','ciead':'exp03/panel/ciead','myco':'exp07/myco_panel'}


def read(path):
    return json.loads(path.read_bytes())


def sha(content):
    return sha256(content).hexdigest()


def checked(name,expected=None):
    path = ROOT/name
    if not path.is_file() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(f'Unexpected source {name}')
    content = path.read_bytes()
    if expected is not None and sha(content)!=expected:
        raise ValueError(f'Frozen source changed: {name}')
    return content


def snapshot():
    files = {p:checked(p) for p in (*MODULES,*DATA)}
    cohort = json.loads(files['exp80/cohort_freeze.json'])
    cohort_sha = sha(files['exp80/cohort_freeze.json'])
    if (cohort['base']!=sha(files['exp64/blind.json']) or cohort['code']!=sha(files['exp80/run.py'])
            or cohort['protocol']!=sha(files['exp80/PROTOCOL.md'])):
        raise ValueError('Exp80 cohort seal does not match the runtime and Exp64 base')
    if json.loads(files['exp64/freeze.json'])['blind']!=cohort['base']:
        raise ValueError('Frozen Exp64 base receipt differs')
    prior_paths = ('exp61/cohort.json','exp62/cohort.json','exp70/cohort.json','exp75/cohort_freeze.json')
    if [sha(files[p]) for p in prior_paths]!=cohort['excluded']:
        raise ValueError('Excluded cohort sources changed')
    guard = json.loads(files['exp53/competition_candidate/native/prediction_freeze.json'])['panels']
    requested = {}
    for panel,folder in PANEL_ROOTS.items():
        spectra = f'{folder}/blind/casmi_blind_panel.parquet'
        manifest = f'{folder}/blind/blind_manifest.json'
        files[manifest] = checked(manifest)
        expected = cohort['by_source'][panel]['spectra_sha']
        if json.loads(files[manifest])['sha256']!=expected:
            raise ValueError(f'Blind manifest changed: {panel}')
        files[spectra] = checked(spectra,expected)
        label_file = f'{folder}/labels.json'
        files[label_file] = checked(label_file)
        ins = guard[panel]['inputs']
        for filename in ('frozen_candidate_evidence.parquet','submission_pre_n1c.csv'):
            path, = [p for p in ins if Path(p).name==filename]
            files[path] = checked(path,ins[path])
        for mid,row in cohort['cohort'][panel].items():
            if row:
                requested.setdefault(f"{row['formula']}_{row['sign']}",set()).add(mid)
    ranking_counts, missing = {},{}
    for model in ('iceberg','glacier'):
        available = set()
        for stem,mids in sorted(requested.items()):
            name = f'exp80/ranks_{model}/{stem}.json'
            if not (ROOT/name).exists():
                continue
            candidate = checked(name)
            row = json.loads(candidate)
            if row['cohort']!=cohort_sha or row['model']!=model or set(row['rows'])!=mids:
                raise ValueError(f'Invalid completed rank window: {name}')
            files[name] = candidate
            available.add(stem)
        ranking_counts[model] = len(available)
        missing[model] = sorted(requested.keys()-available)
        # Raw spectra are deliberately omitted. Keep no complete cache pointers.
        files[f'exp70/{model}_downloads.json'] = b'{}\n'
        for stem in missing[model]:
            path = f'exp80/raw/{model}_{stem}.json'
            if (ROOT/path).is_file():
                content = checked(path)
                if json.loads(content).get('state')=='absent':
                    files[path] = content
    file_receipts = {name:dict(bytes=len(blob),sha256=sha(blob)) for name,blob in sorted(files.items())}
    contents = dict(cohort=cohort_sha,windows=len(requested),cached_ranks=ranking_counts,missing_ranks=missing,
                    cache_policy='Rank receipts preserved. External MGF pointers removed because their targets are absent.',
                    environment=dict(PYTHONPATH='exp09/runtime',NUMBA_CACHE_DIR='exp80/numba_cache',
                                     python_packages=['numpy','pandas','pyarrow','requests','rdkit','numba','torch']),
                    files=file_receipts)
    files['EXP80_PAYLOAD.json'] = (json.dumps(contents,indent=2,sort_keys=True)+'\n').encode('utf8')
    return files,contents


def make_zip(files):
    OUTPUT.parent.mkdir(exist_ok=True)
    temporary = OUTPUT.with_suffix('.tmp')
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=6) as archive:
        for path,content in sorted(files.items()):
            item = ZipInfo(path,date_time=(2026,12,8,0,0,0))
            item.compress_type = ZIP_DEFLATED
            archive.writestr(item,content)
    temporary.replace(OUTPUT)


def validate():
    probe = """
from argparse import Namespace
from pathlib import Path
import socket, sys
from tempfile import TemporaryDirectory
import pandas as pd

root = Path.cwd()
sys.path.insert(0, str(root / 'exp80'))
import run
from report import finish

def disabled(*a, **kw):
    raise RuntimeError('Network use during the isolated smoke')
socket.socket.connect = disabled
run.requests.get = disabled

run.run(Namespace(prepare=True))
c = run.cohort()
seal = run.first.sha(run.HERE/'cohort_freeze.json')
base = run.first.read(root/'exp64/blind.json')
guards = run.guards()
assert len(guards) and guards <= set().union(*(set(r) for r in base.values()))
frames = {}
for panel, rows in c['cohort'].items():
    folder = root/run.first.PANELS[panel]
    labels = {r['molecule_id'] for r in run.first.read(folder/'labels.json')}
    frames[panel] = pd.read_parquet(folder/'blind/casmi_blind_panel.parquet')
    assert set(rows) <= labels == set(base[panel]) == set(frames[panel].molecule_id)
for model in ('iceberg','glacier'):
    assert not run.first.read(root/f'exp70/{model}_downloads.json')
    example = next((run.HERE/f'ranks_{model}').glob('*.json'))
    pair = tuple(example.stem.rsplit('_',1))
    receipt = run.window(model,pair,[],frames,None,[0],0,seal)
    assert receipt['model']==model and receipt['cohort']==seal
finish(c,seal,{})
assert (run.HERE/'results.json').is_file()
print('isolated prepare, guards, cached window and report ok:',len(guards),'guards',flush=True)
"""
    with TemporaryDirectory(dir=HERE,prefix='isolated_') as folder:
        root = Path(folder)
        with ZipFile(OUTPUT) as archive:
            if archive.testzip() is not None:
                raise ValueError('Broken payload archive')
            archive.extractall(root)
        manifest = read(root/'EXP80_PAYLOAD.json')
        for path,rec in manifest['files'].items():
            actual = (root/path).read_bytes()
            if len(actual)!=rec['bytes'] or sha(actual)!=rec['sha256']:
                raise ValueError(f'Altered payload member: {path}')
        for directory in ('exp80/numba_cache',):
            (root/directory).mkdir(exist_ok=True)
        env = dict(os.environ,PYTHONPATH=str(root/'exp09/runtime'),NUMBA_CACHE_DIR=str(root/'exp80/numba_cache'))
        result = subprocess.run([sys.executable,'-B','-c',probe],cwd=root,env=env,check=True,
                                capture_output=True,text=True,encoding='utf8')
        return result.stdout.strip()


if __name__=='__main__':
    files,manifest = snapshot()
    make_zip(files)
    print(OUTPUT,OUTPUT.stat().st_size,'bytes',manifest['cached_ranks'],manifest['missing_ranks'],flush=True)
    observed = validate()
    print(observed,flush=True)
    (HERE/'build_receipt.json').write_text(json.dumps(dict(archive='input/payload.zip',bytes=OUTPUT.stat().st_size,
                          sha256=sha(OUTPUT.read_bytes()),smoke=observed,**manifest),indent=2)+'\n',encoding='utf8')
