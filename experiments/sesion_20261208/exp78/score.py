"""Offline FraGNNet inference on one frozen batch, with safe checkpoint loading."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE/'site'),str(ROOT/'exp15/site'),str(HERE/'upstream/fragnnet/src')]
CKPT=HERE/'deploy/fragnnet_e018.ckpt'


def load_checkpoint():
    # The UInt32 array is Lightning's NumPy RNG record. No project globals are allowed.
    safe=[(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),
          np.ndarray,np.dtype,type(np.dtype('uint32'))]
    with torch.serialization.safe_globals(safe):
        return torch.load(CKPT,map_location='cpu',weights_only=True)


def obtain_model():
    from fragnnet.pl_model import FraGNNetPL

    checkpoint=load_checkpoint()
    config=deepcopy(checkpoint['hyper_parameters'])
    config.update(compile=False,finetune=False,device='cpu',accelerator='cpu',num_workers=0,
                  dynamic_batch_sampler=False,pl_enable_progress_bar=False)
    model=FraGNNetPL(**config)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    return model.eval(),config


def spectrum_row(entry, cand_num, idx, arm):
    row=dict(ace=float('nan'),nce=float('nan'))
    energy=entry['ace']
    row['ace']=energy
    for field in ('ace_extra_1','ace_extra_2','nce_extra_1','nce_extra_2'):
        row[field]=float('nan')
    return dict(row,spec_id=idx,group_id=idx,mol_id=cand_num,dset='exp78-local',dset_spec_id=str(idx),
                prec_mz=entry['precursor'],prec_type=entry['adduct'],inst_type=entry['instrument'],
                frag_mode=entry['frag_mode'],peaks=entry[arm])


def score_entry(entry, model, cfg, dag_dir, batch_size):
    from fragnnet.dataset import SpecMolFragDataset
    from fragnnet.utils.frag_utils import _dump_pickle_file, compute_dags, extract_mol_info, get_frag_fp

    options=dict(max_depth=cfg['num_depth']-1,h_prior=True,max_h_transfer=cfg['num_hs'],
                 frag_max_time=8,isotopes=False,nb_isomorphic=False,multi_cut_bfs=False)
    mols,spectra,lookup,failed, dag_sizes=[],[],{},[],[]
    now=monotonic()
    for k,smi in entry['candidates'].items():
        mol=Chem.MolFromSmiles(smi)
        cand=int(sha256(smi.encode()).hexdigest()[:14],16)
        path=Path(get_frag_fp(cand,str(dag_dir),True))
        if not path.is_file():
            try:
                dag=compute_dags(extract_mol_info(mol),**options)
                if dag['reached_depth']<options['max_depth'] and dag.get('interrupted',False):
                    raise RuntimeError('Fragment generation was interrupted')
            except (RuntimeError, ValueError, AssertionError) as exc:
                failed.append((k,type(exc).__name__,str(exc)[:180]))
                continue
            dag_sizes.append(dag['dag_num_nodes'])
            temporary=path.with_name('.pending-'+path.name)
            _dump_pickle_file(str(temporary),dag)
            temporary.replace(path)
        mols.append(dict(mol_id=cand,mol=mol,smiles=smi,formula=rdMolDescriptors.CalcMolFormula(mol)))
        for arm in ('real','donor'):
            idx=len(lookup)
            lookup[idx]=(k,arm)
            spectra.append(spectrum_row(entry,cand,idx,arm))
    dag_seconds=monotonic()-now
    if not spectra:
        return dict(scores={},failures=failed,dag_seconds=dag_seconds)
    ds=SpecMolFragDataset(**{**cfg,'spec_fp':pd.DataFrame(spectra),'mol_fp':pd.DataFrame(mols),
                            'split':'predict_only','frag_dp':str(dag_dir)})
    loader=torch.utils.data.DataLoader(ds,batch_size=batch_size,collate_fn=ds.collate_fn,num_workers=0)
    results={}
    now=monotonic()
    with torch.inference_mode():
        for batch in loader:
            ids=batch['group_id'].view(-1).tolist()
            values=model.inference_with_ground_truth_step(batch,split='test')
            cols={k:v.float().detach().cpu().flatten().tolist() for k,v in values.items()
                  if k in ('cos_sim_0.01','cos_sim_hungarian','true_oos') and v.numel()==len(ids)}
            if 'cos_sim_0.01' not in cols:
                raise RuntimeError(f'No primary 0.01 Da scores among {list(values)}')
            for index,inout in enumerate(ids):
                key,arm=lookup[inout]
                results.setdefault(key,{})[arm]={metric:series[index] for metric,series in cols.items()}
    if 2*len(results)!=len(lookup) or any(set(v)!= {'real','donor'} for v in results.values()):
        raise RuntimeError('Inference did not preserve all candidate and arm pairs')
    return dict(scores=results,failures=failed,dag_seconds=dag_seconds,scoring_seconds=monotonic()-now,
                new_dag_nodes=dag_sizes)


def write_json(path,obj):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)
