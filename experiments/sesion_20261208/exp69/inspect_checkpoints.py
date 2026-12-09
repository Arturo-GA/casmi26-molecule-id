"""Audit the actual contents of the three public simulator releases."""

from hashlib import sha256
import json
from pathlib import PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

import torch

from fetch_assets import HERE, ASSETS, digest


CHECKS = {
    'msg_all':(HERE.parent/'exp01/competition_candidate/audit/official_msg_all.zip',
               {'gen/best.ckpt':'all_gen.ckpt','inten_contr/best.ckpt':'all_inten.ckpt'}),
    'msg_simulation':(ASSETS/'ice_msg_simulation.zip',
                      {'gen/best.ckpt':'simulation_gen.ckpt','inten_contr/best.ckpt':'simulation_inten.ckpt'}),
    'glacier_simulation':(ASSETS/'glacier_msg_simulation.zip',{'best.ckpt':'glacier_simulation.ckpt'}),
    'molnet_orbitrap':(ASSETS/'molnet_orbitrap_v1.4.0.zip',{'molnet_orbitrap_v1.4.0.pt':'molnet_orbitrap_v1.4.0.pt'}),
}


def inspect_weights(path):
    with torch.serialization.safe_globals([(PurePosixPath,'pathlib.PosixPath')]):
        info = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    tensors = info.get('model_state_dict',info.get('state_dict'))
    if not isinstance(tensors,dict):
        raise ValueError('Expected a state dict in the public checkpoint')
    marker = sha256()
    for key,value in sorted(tensors.items()):
        marker.update(key.encode()+str(tuple(value.shape)).encode()+str(value.dtype).encode())
        marker.update(value.contiguous().view(torch.uint8).numpy().tobytes() if value.ndim else value.numpy().tobytes())
    selected = {k:list(v.shape) for k,v in tensors.items()
                if any(t in k.lower() for t in ('adduct', 'inchi', 'instru', 'env', 'ion_embed'))}
    artifact = dict(bytes=path.stat().st_size,sha256=digest(path),state_sha256=marker.hexdigest(),
                    checkpoint_keys=sorted(info),tensor_count=len(tensors),
                    tensor_elements=sum(x.numel() for x in tensors.values()),
                    condition_shapes=selected,metadata={k:v for k,v in info.items() if k in {
                        'hyper_parameters','meta','config','task','version','encoder_mode','source','epoch','global_step','val_cos'}})
    return artifact


def main():
    out={}
    for label,(archive,paths) in CHECKS.items():
        members={}
        with ZipFile(archive) as z:
            for member,name in paths.items():
                path = ASSETS/name
                if not path.exists():
                    tmp = path.with_suffix('.part')
                    with z.open(member) as reader,tmp.open('wb') as target:
                        copyfileobj(reader,target,length=2*1024*1024)
                    tmp.replace(path)
                members[name]=inspect_weights(path)
                print(label,name,members[name]['sha256'],members[name]['state_sha256'],flush=True)
            published_configs={n:z.read(n).decode() for n in z.namelist() if n.endswith('.yaml')}
        out[label]=dict(archive_sha256=digest(archive),members=members,published_configs=published_configs)
    (HERE/'checkpoint_audit.json').write_text(json.dumps(out,indent=2,default=str)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
