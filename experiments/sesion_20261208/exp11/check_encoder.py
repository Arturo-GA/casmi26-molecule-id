"""Check whether the public MIST encoder distinguishes its authors' own compact inputs."""
import argparse
from hashlib import file_digest
from io import BytesIO
import json
import tarfile

import numpy as np
import torch

from encode import HERE, ScaledMIST, collate_spectrum_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['msg-noaug','msg-aug'])
    args = parser.parse_args()
    corpus = HERE/'models/msg_compact.tar.gz'
    with corpus.open('rb') as f:
        assert file_digest(f,'md5').hexdigest()=='13e86837ee49ea81e15f3d096cc636ec'
    keys = ['form_vec','ion_vec','intens','peak_type','lengths','instruments','names']
    arrays = {}
    with tarfile.open(corpus,'r|gz') as tar:
        for entry in tar:
            filename = entry.name.rsplit('/',1)[-1]
            if '/msg/test/part_00000/' in entry.name and filename in {k+'.npy' for k in keys}:
                arrays[filename[:-4]] = np.load(BytesIO(tar.extractfile(entry).read()),allow_pickle=False)
    ids = np.linspace(0,len(arrays['names'])-1,40,dtype=int)
    rows = [{**{k:arrays[k][i] for k in keys if k!='names'},'row_index':j} for j,i in enumerate(ids)]
    batch = collate_spectrum_only(rows)
    batch.pop('row_indices')
    ckpt = HERE/'models'/('mist_ranged.ckpt' if args.model=='msg-noaug' else 'mist_msg_aug.ckpt')
    expected = json.loads((HERE/'upstream_mist/src/mist/artifacts.json').read_bytes())
    table = expected.get('artifacts',expected)
    with ckpt.open('rb') as f:
        digest = file_digest(f,'sha256').hexdigest()
    if digest != table[args.model]['sha256']:
        raise ValueError('Unverified weights')
    checkpoint = torch.load(ckpt,map_location='cpu',weights_only=True)
    model = ScaledMIST(**checkpoint['config']['model'])
    model.load_state_dict(checkpoint['ema_model'], strict=True)
    torch.set_num_threads(4)
    report = {'checkpoint_sha256':digest,'samples':len(rows),'test_cache_sha256':None,'devices':{}}
    with corpus.open('rb') as f:
        report['test_cache_sha256']=file_digest(f,'sha256').hexdigest()
    for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        model.to(dev).eval()
        b = {k:v.to(dev) for k,v in batch.items()}
        with torch.inference_mode():
            encoded = model.encoder(b)
            stages = model.decoder(encoded)
            outputs = stages[-1].float().cpu().numpy()
        report['devices'][dev] = dict(
            distinct_form_inputs=len(np.unique(batch['form_vec'].numpy().reshape(len(rows),-1),axis=0)),
            max_range_spectrum_embedding=float(np.ptp(encoded.cpu().numpy(),axis=0).max()),
            max_ranges_by_stage=[float(np.ptp(z.cpu().numpy(),axis=0).max()) for z in stages],
            max_output_range=float(np.ptp(outputs,axis=0).max()),
            thresholded_unique=len(np.unique(outputs>=.187,axis=0)),
            mean_active_bits=float((outputs>=.187).sum(1).mean()))
    (HERE/'results'/f'{args.model}_official_input_qc.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
