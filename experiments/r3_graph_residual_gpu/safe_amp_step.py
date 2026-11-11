"""Candidate correction for a FUTURE run; not injected into running v1 kernels.

PyTorch AMP docs: https://docs.pytorch.org/docs/stable/notes/amp_examples.html
Use after a finite loss, before any gradient clipping. Supports CPU GradScaler
for a small injected-overflow regression test without consuming a GPU session.
"""
import torch

def optimizer_step(loss,model,optimizer,scaler,max_consecutive_overflows=3):
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite forward loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not gradients:raise RuntimeError('No gradients')
    finite=bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all())
    previous_scale=scaler.get_scale()
    if finite:
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        scaler.step(optimizer);scaler.update();model._consecutive_amp_overflows=0
        return dict(updated=True,gradient_norm=float(norm),scale=scaler.get_scale())
    if not scaler.is_enabled():raise RuntimeError('Nonfinite unscaled gradients without AMP')
    # unscale_ has recorded inf/nan. step MUST skip the optimizer, update backs off.
    scaler.step(optimizer);scaler.update()
    if scaler.get_scale()>=previous_scale:raise RuntimeError('AMP failed to back off on overflow')
    model._consecutive_amp_overflows=getattr(model,'_consecutive_amp_overflows',0)+1
    if model._consecutive_amp_overflows>=max_consecutive_overflows:
        raise RuntimeError('Repeated AMP overflows; stop and diagnose forward/backward')
    return dict(updated=False,reason='AMP overflow; optimizer skipped',scale_before=previous_scale,
                scale_after=scaler.get_scale(),consecutive_overflows=model._consecutive_amp_overflows)

def regression_check():
    torch.set_num_threads(1);torch.manual_seed(1)
    model=torch.nn.Linear(2,1);opt=torch.optim.SGD(model.parameters(),lr=.01)
    scaler=torch.amp.GradScaler('cpu',init_scale=128.)
    x=torch.tensor([[1.,2.]])
    opt.zero_grad(set_to_none=True);before=[p.detach().clone() for p in model.parameters()]
    first=optimizer_step(model(x).square().sum(),model,opt,scaler)
    assert first['updated'] and any(not torch.equal(p,b) for p,b in zip(model.parameters(),before))
    opt.zero_grad(set_to_none=True);before=[p.detach().clone() for p in model.parameters()]
    hook=model.weight.register_hook(lambda grad: torch.full_like(grad,float('inf')))
    second=optimizer_step(model(x).square().sum(),model,opt,scaler);hook.remove()
    assert not second['updated'] and second['scale_after']==second['scale_before']/2
    assert all(torch.equal(p,b) for p,b in zip(model.parameters(),before))
    opt.zero_grad(set_to_none=True)
    third=optimizer_step(model(x).square().sum(),model,opt,scaler)
    assert third['updated'] and model._consecutive_amp_overflows==0
    return dict(status='PASS',device='CPU only',finite_update=first,injected_overflow=second,recovery_update=third,
                scope='Optimizer overflow handling only; not an end-to-end GPU rerun or proof of R3 root cause')

if __name__=='__main__':
    import json
    from pathlib import Path
    result=regression_check();Path(__file__).with_name('safe_amp_step_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
