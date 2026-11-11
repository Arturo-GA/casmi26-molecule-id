"""CPU replay directly from saved linear weights, without importing reader.py."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,torch

torch.set_num_threads(1);torch.set_num_interop_threads(1)
cfg=read(HERE/'config.json');trained=read(HERE/'readers_trained.json')
assert (HERE/'predicted.json').exists()
split=np.load(HERE/'inputs/split.npy');fit=split==0;dev=np.flatnonzero(split==2)
pick=np.random.default_rng(333359).choice(len(dev),128,replace=False);result={}
for arm in cfg['arms']:
    ckpt=torch.load(HERE/f'models/{arm}_best.pt',map_location='cpu',weights_only=False)
    s=ckpt['model'];features=np.load(HERE/f'features/{arm}.npy',mmap_mode='r')
    mean=features[fit].mean(0,dtype=np.float64).astype(np.float32)
    std=np.maximum(features[fit].std(0,dtype=np.float64),cfg['feature_std_floor']).astype(np.float32)
    np.testing.assert_array_equal(mean,s['mean'].numpy());np.testing.assert_array_equal(std,s['std'].numpy())
    x=(features[dev[pick]]-mean)/std
    weighted=x@s['fingerprint.weight'].numpy().T+s['fingerprint.bias'].numpy()
    weighted[:,~s['fp_active'].numpy()]=(s['prior_logit']+s['positive_weight'].log()).numpy()[~s['fp_active'].numpy()]
    predicted=weighted-s['positive_weight'].log().numpy()
    props=x@s['properties.weight'].numpy().T+s['properties.bias'].numpy();props[:,~s['property_active'].numpy()]=0
    saved=np.load(HERE/f'predictions/{arm}_logits.npy',mmap_mode='r')[pick]
    saved_props=np.load(HERE/f'predictions/{arm}_properties.npy',mmap_mode='r')[pick]
    np.testing.assert_allclose(predicted,saved,rtol=3e-5,atol=3e-5)
    np.testing.assert_allclose(props,saved_props,rtol=3e-5,atol=3e-5)
    history=read(HERE/f'models/{arm}_curve.json')['history'][1:]
    selected=min(history,key=lambda item:item['score'])
    assert ckpt['epoch']==selected['epoch']==trained['arms'][arm]['selected_epoch']
    assert ckpt['run_freeze_sha256']==sha(HERE/'RUN_FREEZE.json')
    assert not ckpt['backbone_updated'] and not trained['arms'][arm]['development_labels_used_for_training']
    result[arm]=dict(fit_only_normalizers=True,selected_epoch=selected['epoch'],queries_replayed=len(pick),
        max_logit_error=float(abs(predicted-saved).max()),max_property_error=float(abs(props-saved_props).max()))
save(HERE/'checks/reader_cpu_replay.json',dict(status='PASS',utc=utc(),arms=result,
    independent_matrix_multiplication=True,reader_module_imported=False,cuda_used=False))
print(json.dumps(result,indent=2))
