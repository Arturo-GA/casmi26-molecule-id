"""Technical checks on fit data only; disposable updates, never saved for fitting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from selector_model import *

def main():
    settings(); data = FitData(); start = time.monotonic()
    batch = data.batch(np.arange(128), 46000)
    records = {}
    for arm in ARMS:
        torch.manual_seed(459); torch.cuda.manual_seed_all(459)
        net = Selector(arm).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=.01)
        net.eval()
        with torch.no_grad():
            initial = net(batch['features'], batch['valid'])
            uniform = batch['valid'].float() / batch['valid'].sum(1)[:, None]
            assert torch.equal(initial, uniform)
        tick = time.monotonic()
        for _ in range(3):
            net.train(); opt.zero_grad(set_to_none=True)
            weights = net(batch['features'], batch['valid'])
            loss, terms = data.loss(weights, batch)
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - tick
        net.eval()
        with torch.no_grad():
            weights = net(batch['features'], batch['valid'])
            permutation = torch.tensor([5, 0, 3, 1, 4, 2], device='cuda')
            permuted = net(batch['features'][:, permutation], batch['valid'][:, permutation])
            error = float((permuted - weights[:, permutation]).abs().max())
            assert error < 2e-6
            perturbed = batch['features'].clone()
            perturbed[~batch['valid']] = 100
            padding_error = float((net(perturbed, batch['valid']) - weights).abs().max())
            assert padding_error < 2e-6
            if arm == 'metadata':
                perturbed = batch['features'].clone()
                perturbed[..., :320] = 20; perturbed[..., 342:] = -20
                assert torch.equal(net(perturbed, batch['valid']), weights)
        records[arm] = dict(parameters=sum(p.numel() for p in net.parameters()), seconds_per_update=elapsed/3, loss=float(loss.detach()), gradient=float(norm),
                            permutation_max_error=error, padding_max_error=padding_error, uniform_initialization_exact=True)
        del net, opt
    save(HERE / 'checks/selector_smoke.json', dict(utc=utc(),seconds=time.monotonic()-start,models=records,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        disposable_fit_updates=True,model_saved=False,estimated_training_minutes=2048*3*sum(v['seconds_per_update'] for v in records.values())/60))
    log('SELECTOR_SMOKE_OK', models=records)

if __name__ == '__main__':
    main()
