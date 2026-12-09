"""Run the identical portable candidate on two additional acquisitions of each Rypar standard."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import evaluate, summarize


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    pkg = HERE/'competition_candidate/dataset'
    manifest = json.loads((pkg/'casmi26_exp14_manifest.json').read_bytes())
    for n,h in manifest['mounted_sha256'].items():
        if digest(pkg/n)!=h:
            raise ValueError('Unverified package')
    base = ROOT/'exp03/base531/results'
    with TemporaryDirectory(dir=HERE/'energies') as tmp:
        stage = Path(tmp)
        with ZipFile(pkg/'casmi26_exp14_inference.zip') as z:
            if set(z.namelist()) != set(manifest['source_sha256']):
                raise ValueError('Source index mismatch')
            for n,h in manifest['source_sha256'].items():
                target = (stage/n).resolve()
                if not target.is_relative_to(stage.resolve()) or sha256(z.read(n)).hexdigest()!=h:
                    raise ValueError('Unverified member')
                z.extract(n,stage)
        for energy in (40,60):
            folder = HERE/'energies'/str(energy)
            query = folder/'queries.parquet'
            stamp = json.loads((folder/'manifest.json').read_bytes())
            if stamp['blind_sha256'] != digest(query):
                raise ValueError('Changed acquisitions')
            cmd = [sys.executable,'-B',str(stage/'run_exp14.py'),'--query',str(query),
                   '--base',str(base/'replay_ranked.csv'),'--vt',str(base/'vt_lists.json'),
                   '--checkpoint',str(pkg/'mist_msg_aug.ckpt'),'--output',str(folder/'ranked.csv'),
                   '--receipt',str(folder/'receipt.json'),'--proposals',str(folder/'proposals.csv'),'--device','cuda:0']
            subprocess.run(cmd,check=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'exp11/site'),PYTHONNOUSERSITE='1'))
    labels = pd.read_json(ROOT/'exp03/panel/labels.json')
    prior = pd.read_csv(base/'replay_ranked.csv',keep_default_na=False)
    for energy in (40,60):
        folder = HERE/'energies'/str(energy)
        proposals = pd.read_csv(folder/'proposals.csv')
        pairs = evaluate(labels,prior,proposals,['real'])
        pairs = pairs[pairs.rule.eq('fifth')]
        pairs.to_csv(folder/'paired.csv',index=False)
        report = summarize(pairs)
        report['rescued_names'] = pairs.loc[pairs.original_rank.eq(0)&pairs.final_rank.gt(0),'molecule_id'].map(
            labels.set_index('molecule_id').name).tolist()
        (folder/'scores.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(energy,json.dumps(report),flush=True)


if __name__=='__main__':
    main()
