"""Assemble the public base plus a frozen, reproducible simulator integration."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from catalogues import Catalogue, PROTON
from retrieve import SUPPORTED, REPO, compare_rows, prepare_scan, make_queries, rank_catalogue
from novel_score import consensus

sys.path.insert(0,str(REPO/'kaggle'))
from casmi26_retrieval import ADDUCTS, neutral_mass


def sources():
    header = 'from collections import defaultdict\nimport numpy as np\nimport pandas as pd\nfrom numba import njit\nimport sys\n'
    core = header + '\nPROTON = ' + repr(PROTON) + '\nSUPPORTED = ' + repr(SUPPORTED) + '\n'
    for func in (Catalogue,compare_rows.py_func,prepare_scan,make_queries,rank_catalogue,consensus):
        core += '\n'+inspect.getsource(func)
    neutral = 'import numpy as np\nADDUCTS = ' + repr(ADDUCTS) + '\n' + inspect.getsource(neutral_mass)
    return {'sim_core.py':core,'casmi26_retrieval.py':neutral,
            'metric_key.py':(REPO/'tools/metric_key.py').read_text(encoding='utf-8'),
            'apply_consensus.py':(HERE/'apply_consensus.py').read_text(encoding='utf-8')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('agreement','both_top5'),default='agreement')
    p.add_argument('--where',choices=('tail','fifth'),default='tail')
    args = p.parse_args()
    modules = sources()
    staging = HERE/'runtime'
    staging.mkdir(exist_ok=True)
    for name,source in modules.items():
        compile(source,name,'exec')
        (staging/name).write_text(source,encoding='utf-8')
    upstream = ROOT/'baseline/kaggle_v1'
    meta = json.loads((upstream/'kernel-metadata.json').read_bytes())
    raw = (upstream/meta['code_file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
    nb = json.loads(raw)
    boot = '''
from pathlib import Path as _simpath
import hashlib as _simhash
import subprocess as _simsub
import sys as _simsys
import zipfile as _simzip
from tempfile import TemporaryDirectory as _simdir
if IS_RERUN:
    if not RUN_PIPELINE or not PIPELINE_DONE:
        raise RuntimeError('Public CASMI base did not finish')
    def _simasset(name):
        found = list(_simpath('/kaggle/input').rglob(name))
        if len(found) != 1:
            raise ValueError(f'Expected one input matching {name}, found {len(found)}')
        return found[0]
    _pack = _simasset('casmi_isdb_lotus_v5.npz')
    _ice = _simasset('par_smiles.json').parent
    with _simdir(dir=ROOT) as _tmp:
        _dir = _simpath(_tmp)
        _sd = _dir/'indices'
        with _pack.open('rb') as _reader:
            if _simhash.file_digest(_reader,'sha256').hexdigest()!=_simdigest:
                raise ValueError('Unexpected ISDB archive')
        with _simzip.ZipFile(_pack) as _archive:
            _archive.extractall(_sd)
        for _name,_data in _simmodules.items():
            (_dir/_name).write_text(_data,encoding='utf-8')
        _simsub.run([_simsys.executable,'-B',str(_dir/'apply_consensus.py'),
                     '--query',str(COMP/'test.parquet'),'--base',str(ROOT/'submission.csv'),
                     '--output',str(ROOT/'submission.csv'),'--ice',str(_ice),
                     '--lotus_pos',str(_sd/'lotus_pos'),'--lotus_neg',str(_sd/'lotus_neg'),
                     '--where',_simwhere,'--arm',_simarm],check=True)
'''
    index_digest = json.loads((HERE/'isdb_manifest.json').read_bytes())['sha256']
    add = f'_simmodules = {modules!r}\n_simwhere = {args.where!r}\n_simarm = {args.arm!r}\n_simdigest = {index_digest!r}\n' + boot
    compile(add,'casmi-simulator-integration','exec')
    nb['cells'].append(dict(cell_type='code',id='whole-molecule-simulation',execution_count=None,
                            metadata={},outputs=[],source=add))
    suffix = 'agree' if args.arm=='agreement' else 'top5'
    name = 'casmi26-0531-sim-'+suffix+'-'+args.where
    dest = HERE/'kernel'/name
    dest.mkdir(parents=True,exist_ok=True)
    meta.pop('id_no',None)
    meta.update(id='jarturo/'+name,title=name,code_file=name+'.ipynb',is_private=True)
    meta['dataset_sources'] += ['jarturo/casmi26-parent-sim','jarturo/casmi26-isdb-lotus-v5-index']
    (dest/meta['code_file']).write_text(json.dumps(nb,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
