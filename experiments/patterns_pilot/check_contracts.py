"""Small CPU-only checks of actual pilot network and masked reconstruction loss."""
import ast
import json
from pathlib import Path
import torch
import numpy as np

torch.set_num_threads(1)
root=Path(__file__).parent
tree=ast.parse((root/'pilot.py').read_text(encoding='utf-8'))
node=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='Net')
namespace={'torch':torch,'bins':1500,'nlabels':268}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])), '<pilot Net>', 'exec'),namespace)
prepare=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_inputs')
exec(compile(ast.fix_missing_locations(ast.Module(body=[prepare],type_ignores=[])), '<pilot prepare_inputs>', 'exec'),namespace)
model=namespace['Net']()
inputs=torch.zeros(4,3005)
inputs[:,[85,121,153]]=0.5
inputs[:,-5:]=torch.rand(4,5)
assert model(inputs).shape==(4,268)
mask=torch.rand(4,3000)<0.3
masked=inputs.clone();masked[:,:3000]*=~mask
assert torch.equal(masked[:,-5:],inputs[:,-5:])
reconstructed=model.decoder(model.encoder(masked))
loss=((reconstructed-inputs[:,:3000])**2*(1+50*(inputs[:,:3000]>0))*mask).sum()/mask.sum().clamp_min(1)
loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.encoder.parameters())
baseline=inputs.clone();baseline[:,:3000]=0
assert baseline[:,:3000].count_nonzero()==0
assert torch.equal(baseline[:,-5:],inputs[:,-5:])
metadata=json.loads((root/'kernel-metadata.json').read_text())
assert metadata['is_private'] and not metadata['enable_internet']
assert metadata['model_sources']==[]

# Regression: reproduce the EXACT NumPy promotion that broke Kaggle v2.
spectra=np.zeros((4,3000),dtype=np.float32)
spectra[:,[85,121,153]]=0.5
raw_meta=np.arange(20,dtype=np.float32).reshape(4,5)
counts=np.array([1,2,3,1],dtype=np.int32)
truth=np.zeros((4,268),dtype=np.float32);truth[:,0]=1
old=np.concatenate([spectra,raw_meta/counts[:,None]],axis=1)
assert old.dtype==np.float64
try:
    model(torch.tensor(old))
except RuntimeError as exc:
    assert 'dtype' in str(exc)
else:
    raise AssertionError('Regression fixture no longer reproduces original failure')
tx,ty=namespace['prepare_inputs'](spectra,raw_meta,counts,truth,'cpu')
assert tx.dtype==ty.dtype==next(model.parameters()).dtype==torch.float32
np.testing.assert_allclose(tx[:,-5:].numpy(),raw_meta/counts[:,None],rtol=1e-6)
for arm in ['metadata_only','supervised_spectra','masked_pretraining']:
    net=namespace['Net']()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    features=tx.clone()
    if arm=='metadata_only':features[:,:3000]=0
    if arm=='masked_pretraining':
        mask=torch.rand(4,3000)<.3
        masked=features.clone();masked[:,:3000]*=~mask
        pred=net.decoder(net.encoder(masked))
        loss=((pred-features[:,:3000])**2*(1+50*(features[:,:3000]>0))*mask).sum()/mask.sum().clamp_min(1)
        opt.zero_grad();loss.backward();opt.step()
    before=net.head.weight.detach().clone()
    logits=net(features)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,:12],ty[:,:12])
    loss+=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,12:],ty[:,12:])
    opt.zero_grad();loss.backward();opt.step()
    assert torch.isfinite(loss) and not torch.equal(before,net.head.weight)
    with torch.no_grad():
        predictions=torch.sigmoid(net(features)).numpy()
    assert predictions.shape==(4,268) and np.isfinite(predictions).all()
for invalid in [np.array([0,1,1,1]),np.array([1,1])]:
    try:namespace['prepare_inputs'](spectra,raw_meta,invalid,truth,'cpu')
    except ValueError:pass
    else:raise AssertionError('Invalid counts accepted')
print('PASS: reproduced original Double/Float failure; actual input conversion fixed; all 3 arms completed CPU optimizer steps and prediction; invalid counts rejected. No GPU used.')
