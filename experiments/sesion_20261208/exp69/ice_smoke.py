"""Check what the public ICEBERG checkpoints actually return for each mode."""

import json
from pathlib import PurePosixPath
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from molnet_run import HERE,ROOT,MODEL,ASSETS,FIXTURES,MODES,digest,read,save


PACKAGE=ROOT/'exp01/competition_candidate/audit'
sys.path.insert(0,str(PACKAGE))
sys.path.insert(0,str(PACKAGE/'site'))
import ice_runner as runner


def build(weights,env):
    from ms_pred.common import chem_utils as chemistry
    from ms_pred.iceberg import gen_model,inten_model,joint_model

    chemistry.user_cache_dir=lambda _name,*args,**kwargs:str(HERE/'ice_cache')
    objects=[]
    for cls,path in zip((gen_model.FragGNN,inten_model.IntenGNN),weights,strict=True):
        with torch.serialization.safe_globals([(PurePosixPath,'pathlib.PosixPath')]):
            ckpt=torch.load(path,map_location='cpu',weights_only=True)
        model=cls(**ckpt['hyper_parameters'])
        model.load_state_dict(ckpt['state_dict'],strict=True)
        objects.append(model)
    network=joint_model.JointModel(*objects).eval()
    runner._speed_patches()
    return network


def main():
    torch.set_num_threads(2)
    log=runner.Log(False)
    env=runner.setup_env(SimpleNamespace(pkg=str(PACKAGE),site='none',any_rdkit=False),log)
    import ms_pred.common.chem_utils as chemistry

    register=read(HERE/'checkpoint_audit.json')
    sets={'msg_all':('all_gen.ckpt','all_inten.ckpt'),
          'msg_simulation':('simulation_gen.ckpt','simulation_inten.ckpt')}
    result={}
    for name,filenames in sets.items():
        paths=[ASSETS/f for f in filenames]
        assert all(digest(p)==register[name]['members'][p.name]['sha256'] for p in paths)
        net=build(paths,env)
        model=runner.Predictor(net,'cpu',2,log)
        jobs={(smiles,adduct,'Orbitrap',20.) for smiles in FIXTURES.values() for adduct in MODES.values()}
        assert model.predict(jobs,time.time()+45)
        result[name]={}
        for sid,smiles in FIXTURES.items():
            stats={}
            for mode,adduct in MODES.items():
                peaks=model.cache[smiles,adduct,'Orbitrap',20.]
                entry={'adduct_index':chemistry.ion2onehot_pos[adduct],'available':peaks is not None}
                if peaks:
                    x,y=peaks
                    entry.update(peaks=len(x),range=[float(x.min()),float(x.max())] if len(x) else [],
                                 top_fragments=[[float(x[i]),float(y[i])] for i in np.argsort(-y)[:5]])
                stats[mode]=entry
            result[name][sid]=stats
    save(HERE/'ice_smoke.json',dict(rdkit=env,lookup={a:chemistry.ion2onehot_pos[a] for a in MODES.values()},
                                  inputs=FIXTURES,profiles=result))
    print(result,flush=True)


if __name__=='__main__':
    main()
