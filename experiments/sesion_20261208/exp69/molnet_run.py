"""Freeze a small negative panel and run the pinned 3DMolMS Orbitrap release."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from fetch_assets import HERE, ASSETS, digest


ROOT = HERE.parent
ORIGINAL = ROOT/'exp15/rypar_negative'
PACKAGE = HERE/'mol_site'
MODEL = ASSETS/'molnet_orbitrap_v1.4.0.pt'
ENERGIES = (10,20,40)
MODES = {'negative':'[M-H]-','positive':'[M+H]+'}
FIXTURES = {'salicylic_acid':'O=C(O)c1ccccc1O','succinic_acid':'O=C(O)CCC(=O)O'}


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    text=json.dumps(obj,indent=2,allow_nan=False)+'\n'
    path.write_text(text,encoding='utf-8')


def freeze():
    prior=ORIGINAL/'frozen_input.json'
    prior_receipt=ORIGINAL/'fiora_receipt.json'
    mgf=ORIGINAL/'fiora.mgf'
    lock=read(prior)
    assert all(digest(ROOT/f)==sha for f,sha in lock['inputs'].items())
    assert digest(mgf)==read(prior_receipt)['mgf_sha256']
    candidate=sorted(lock['candidates'],key=lambda r:sha256(('exp69-neg-v1|'+r['molecule_id']).encode()).digest())[:8]
    for row in candidate:
        row['candidates']=row['candidates'][:8]
    audit=HERE/'checkpoint_audit.json'
    assert digest(MODEL)==read(audit)['molnet_orbitrap']['members'][MODEL.name]['sha256']
    deps=[HERE/'PROTOCOL.md',Path(__file__),prior,prior_receipt,mgf,MODEL,audit,
          PACKAGE/'molnetpack/config/encoding_etkdgv3.yml',PACKAGE/'molnetpack/config/molnet.yml',
          PACKAGE/'molnetpack-1.4.0.dist-info/RECORD']
    return dict(queries=candidate,fixtures=FIXTURES,energies=ENERGIES,modes=MODES,
                deps={p.relative_to(ROOT).as_posix():digest(p) for p in deps})


def main():
    spec=freeze()
    save(HERE/'fixture_freeze.json',spec)
    sys.path.insert(0,str(PACKAGE))
    from molnetpack import MolNet
    from molnetpack.checkpoints import validate_checkpoint_config
    from molnetpack.data_utils.encoding import parse_collision_energy,precursor_calculator
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors

    start=perf_counter()
    torch.set_num_threads(3)
    model=MolNet(device='cpu',seed=42,checkpoint_dir=str(ASSETS))
    cfg=model.data_config['encoding']
    vocabulary=cfg['precursor_type']
    assert vocabulary['[M-H]-']==[0,1,0,0,0] and vocabulary['[M+H]+']==[1,0,0,0,0]
    weights=torch.load(MODEL,map_location='cpu',weights_only=True,mmap=True)
    assert weights['version']=='1.4.0' and weights['task']=='msms'

    def load_strict(task_name,path,instrument):
        assert task_name=='msms' and Path(path)==MODEL and instrument=='orbitrap'
        validate_checkpoint_config(weights,model.msms_config['model'],MODEL)
        model.msms_model.load_state_dict(weights['model_state_dict'],strict=True)

    model.load_checkpoint=load_strict
    wanted=dict(FIXTURES)
    for query in spec['queries']:
        wanted.update((c['token'],c['smiles']) for c in query['candidates'])
    model.load_smiles(list(wanted.values()),precursor_type=MODES['negative'],collision_energy='20 eV',ids=list(wanted))
    geometries={row['title']:row for row in model.get_data()}
    print('Stable geometries',len(geometries),'/',len(wanted),flush=True)
    skipped=sorted(set(wanted)-geometries.keys())

    def vary(row,mode,energy):
        adduct=MODES[mode]
        mass=Descriptors.MolWt(Chem.MolFromSmiles(row['smiles']))
        mz=precursor_calculator(adduct,mass)
        _,nce=parse_collision_energy(f'{energy} eV',precursor_mz=mz,charge=int(cfg['type2charge'][adduct]))
        return dict(row, title=f'{row["title"]}_{mode}_{energy}',env=np.asarray([nce,*vocabulary[adduct]]))

    for sid,smiles in FIXTURES.items():
        for mode,adduct in MODES.items():
            model.load_smiles(smiles,precursor_type=adduct,collision_energy='10 eV',ids=['verify'])
            direct,=model.get_data()
            copy=vary(geometries[sid],mode,10)
            for name in ('env','mol','neighbor_idx','neighbor_mask'):
                assert np.array_equal(copy[name],direct[name]),name
    prepared=[vary(row,mode,energy) for row in geometries.values() for mode in MODES for energy in ENERGIES]
    model._set_data(prepared,batch_size=8,source='Verified shared conformations')
    scores=model.pred_msms(path_to_checkpoint=MODEL,instrument='orbitrap')
    assert len(scores)==len(prepared) and set(scores['Precursor Type'])==set(MODES.values())
    result={}
    for _,row in scores.iterrows():
        result[row.ID]=dict(adduct=row['Precursor Type'],api_ev=row['Collision Energy'],
                            mz=[float(x) for x in row['Pred M/Z'].split(',') if x],
                            intensity=[float(x) for x in row['Pred Intensity'].split(',') if x])
    outputs=HERE/'profiles.json.gz'
    outputs.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    save(HERE/'profiles_freeze.json',dict(fixture=digest(HERE/'fixture_freeze.json'),profiles=digest(outputs),
                                        profiles_count=len(result),skipped=skipped,vocabulary=vocabulary,
                                        rdkit=rdBase.rdkitVersion,seconds=perf_counter()-start))
    print('Wrote',len(result),'profiles in',round(perf_counter()-start,2),'seconds',flush=True)


if __name__=='__main__':
    main()
