"""Paired selector fitting with A-only epoch selection. B is not loaded here."""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from selector_model import *
from panel import Panel, summary, eligible

def main():
    assert not (HERE / 'TRAINING_COMPLETE.json').exists()
    settings(); disk()
    for rel, digest in read(HERE / 'TRAINING_FREEZE.json')['files'].items():
        assert sha(ROOT / rel) == digest, rel
    started = time.monotonic()
    data = FitData(); panel = Panel('A')
    total = 2048; warmup = int(total*.05)
    records = []
    def schedule(step):
        if step < warmup:
            return (step+1)/warmup
        return .1 + .9*.5*(1+math.cos(math.pi*min(1, (step-warmup)/(total-warmup))))
    for seed in SEEDS:
        nets, opts, schedulers = {}, {}, {}
        for arm in ARMS:
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            net = Selector(arm).cuda()
            nets[arm] = net
            opts[arm] = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=.01, foreach=False)
            schedulers[arm] = torch.optim.lr_scheduler.LambdaLR(opts[arm], schedule)
        best = {}
        def evaluate(epoch):
            reports = {}
            for arm, net in nets.items():
                weights = weights_for(net, panel.features, panel.views['offsets'])
                metrics = panel.evaluate(weights)
                if epoch == 0:
                    np.testing.assert_allclose(weights, panel.uniform, atol=3e-8, rtol=0)
                    np.testing.assert_allclose(metrics, panel.baseline, atol=1e-12, rtol=0)
                np.savez_compressed(HERE / f'evaluation/A_{seed}_{arm}_epoch{epoch}.npz', weights=weights, metrics=metrics)
                score = float(metrics[:, 0].mean())
                improved = epoch == 0 or (eligible(metrics, panel.baseline) and score > best[arm]['mrr25']+1e-12)
                if improved:
                    best[arm] = dict(epoch=epoch, mrr25=score, metrics=summary(metrics))
                    checkpoint(HERE / f'models/{seed}_{arm}_best.pt', dict(arm=arm,seed=seed,epoch=epoch,model=net.state_dict(),selected_on='A_only',
                        training_freeze_sha256=sha(HERE/'TRAINING_FREEZE.json')))
                reports[arm] = dict(metrics=summary(metrics), selected=improved, best=best[arm])
            save(HERE / f'evaluation/A_{seed}_epoch{epoch}.json', dict(utc=utc(),arms=reports))
            log('EPOCH_EVALUATION', seed=seed, epoch=epoch, arms=reports)
        evaluate(0)
        step = 0
        for epoch in range(1, 9):
            order = np.random.default_rng(seed*100+epoch).permutation(32768)
            sums = {arm: np.zeros(4) for arm in ARMS}
            for lo in range(0, len(order), 128):
                batch = data.batch(order[lo:lo+128], seed*100000+step)
                for arm, net in nets.items():
                    torch.manual_seed(seed*100000+step); torch.cuda.manual_seed_all(seed*100000+step)
                    net.train(); opts[arm].zero_grad(set_to_none=True)
                    weights = net(batch['features'], batch['valid'])
                    loss, terms = data.loss(weights, batch)
                    assert torch.isfinite(loss), (seed,epoch,step,arm)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                    opts[arm].step(); schedulers[arm].step()
                    sums[arm] += [float(loss.detach()), *[float(t.detach()) for t in terms]]
                step += 1
                if step % 64 == 0:
                    done = SEEDS.index(seed)*2048+step
                    elapsed = time.monotonic()-started
                    state('TRAINING_SELECTORS', active_process=True,pid=os.getpid(),seed=seed,epoch=epoch,step=done,total_steps=6144,
                        eta_minutes=elapsed/max(1,done)*(6144-done)/60,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                    log('TRAIN_PROGRESS',seed=seed,epoch=epoch,step=done,total_steps=6144,minutes=elapsed/60)
            evaluate(epoch)
            record = dict(seed=seed,epoch=epoch,losses={a:(s/256).tolist() for a,s in sums.items()},best=best.copy())
            records.append(record)
            checkpoint(HERE/f'models/{seed}_last.pt',dict(seed=seed,epoch=epoch,step=step,models={a:n.state_dict() for a,n in nets.items()},
                optimizers={a:o.state_dict() for a,o in opts.items()},schedulers={a:s.state_dict() for a,s in schedulers.items()},best=best,
                rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),training_freeze_sha256=sha(HERE/'TRAINING_FREEZE.json')))
            save(HERE/'training_history.json',records)
            disk()
        assert step == 2048
        del nets, opts, schedulers
        torch.cuda.empty_cache()
    save(HERE/'TRAINING_COMPLETE.json',dict(utc=utc(),minutes=(time.monotonic()-started)/60,seeds=list(SEEDS),arms=list(ARMS),
        steps_per_seed=2048,paired_total_steps=6144,optimizer_updates=18432,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        training_freeze_sha256=sha(HERE/'TRAINING_FREEZE.json'),B_used_for_selection=False))
    state('TRAINED_PENDING_LOCKED_B',active_process=False,pid=None,step=6144,total_steps=6144,eta_minutes=0)

if __name__ == '__main__':
    main()
