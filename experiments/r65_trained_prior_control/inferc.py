import sys,time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtimec import *
from pure65 import window, public_functions
from transfer_run import external_batch

def loadnpz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

@torch.no_grad()
def score(packed, feature, logits, heads):
    assert len(feature['globals']) == 1
    result = {name:[] for name in heads}
    result['frozen'] = []
    maximum = 0.
    z = torch.as_tensor(np.array(logits, copy=True)[None,:], device='cuda', dtype=torch.float32)
    for start in range(0, len(packed), 64):
        bits = np.unpackbits(np.asarray(packed[start:start+64]), axis=1).astype(np.float32)
        raw = bits.astype(float) @ np.asarray(logits, float)
        base = torch.as_tensor(raw[None,:], device='cuda', dtype=torch.float64)
        fp = torch.as_tensor(bits[None,:,:], device='cuda')
        result['frozen'].append(raw)
        for name, head in heads.items():
            scores, residual = head(fp, feature['global_mean'], feature['globals'], z, base)
            assert torch.isfinite(scores).all()
            result[name].append(scores[0].cpu().numpy())
            maximum = max(maximum, float(residual.abs().max()))
    return {k:np.concatenate(v) if v else np.array([],float) for k,v in result.items()}, maximum

@torch.no_grad()
def infer(data, contract, encoder, heads):
    began = time.monotonic()
    assert not (C/'SCORE_FREEZE.json').exists()
    encoder.eval()
    for h in heads.values(): h.eval()
    fp = np.load(c.R35/'catalogue/fingerprints.npy', mmap_mode='r')
    groups = np.load(A/'inputs/catalogue_groups.npy')
    mass = np.load(A/'inputs/catalogue_mass.npy')
    order = np.argsort(mass, kind='stable'); masses = mass[order]
    names = list(ARMS) + ['frozen']
    files, counts = [], {}
    encoder_error = base_error = residual_max = 0.
    positions = np.load(c.R63/'inputs/internal_positions.npy')
    for panel in ('outer','internal'):
        if panel == 'outer':
            pairs = np.load(c.R34/'inputs/development_pairs.npy')
            obs = loadnpz(c.R35/'inputs/development_observed.npz')
            logits = np.load(c.R63/'transfer/predictions/mass_outer.npy', mmap_mode='r')
            ref = loadnpz(B/'outer_scores.npz')
        else:
            pairs = np.load(c.R63/'inputs/internal_pairs.npy')
            obs = {k:v[positions] for k,v in loadnpz(c.R35/'inputs/internal_observed.npz').items()}
            logits = np.load(c.R63/'predictions/2400_mass_internal.npy', mmap_mode='r')
            ref = loadnpz(A/'internal_scores.npz')
        buffers = {name:[] for name in names}
        ids, offsets = [], [0]
        for q, pair in enumerate(pairs):
            assert time.monotonic()-began < 3600
            batch = a.old.batch(data, pair[None,:])
            f = encode(encoder, batch, contract, np.zeros(2,int))
            encoder_error = max(encoder_error, float(np.max(abs(f['logits'][0].cpu().numpy()-logits[q]))))
            ix = window(masses, order, obs['neutral'][q], obs['precursor'][q], 20)
            gi, inverse = np.unique(groups[ix], return_inverse=True)
            values, maximum = score(fp[ix], f, logits[q], heads)
            residual_max = max(residual_max, maximum)
            lo, hi = ref['offsets'][q:q+2]
            assert np.array_equal(gi, ref['ids'][lo:hi])
            buffers['query_65065'].append(ref['global'][lo:hi])
            for name, value in values.items():
                grouped = np.full(len(gi), -np.inf)
                np.maximum.at(grouped, inverse, value)
                assert np.isfinite(grouped).all()
                buffers[name].append(grouped)
                if name == 'frozen' and len(gi):
                    base_error = max(base_error, float(np.max(abs(grouped-ref['frozen'][lo:hi]))))
            ids.append(gi); offsets.append(offsets[-1]+len(gi))
            del f, batch
            if q%128 == 0:
                state('FROZEN_INFERENCE', active_process=True, pid=a.os.getpid(), panel=panel,
                      queries_done=q, queries_total=len(pairs), seconds=time.monotonic()-began)
        path = C/f'{panel}_scores.npz'
        np.savez_compressed(path, ids=np.concatenate(ids), offsets=np.array(offsets),
                            **{name:np.concatenate(v) for name,v in buffers.items()})
        files.append(path); counts[panel] = dict(queries=len(pairs), candidate_rows=offsets[-1])
        print('FROZEN', panel, counts[panel], flush=True)
    x = loadnpz(c.R37/'inputs/spectra.npz')
    pools = c.read(c.R37/'inputs/candidate_pools.json')
    efp = np.load(c.R37/'inputs/fingerprints.npy')
    logits = np.load(c.R63/'transfer/predictions/mass_external_query.npy', mmap_mode='r')
    spectral = np.load(c.R63/'transfer/predictions/mass_external_spectral.npy', mmap_mode='r')
    ref = loadnpz(A/'external_scores.npz'); old_orders = loadnpz(A/'external_orders.npz')
    fuse, _ = public_functions()
    buffers = {name:[] for name in names}; orders = {name:[] for name in names}; offsets = [0]
    for q, pool in enumerate(pools):
        assert time.monotonic()-began < 3600
        rows = np.flatnonzero(x['query'] == q)
        f = encode(encoder, external_batch(x,rows), contract, np.zeros(len(rows),int))
        encoder_error = max(encoder_error, float(np.max(abs(f['spectrum_logits'].cpu().numpy()-spectral[rows]))))
        reps = np.array(sorted({r for item in pool['identities'] for r in item['representations']}),int)
        where = {int(r):j for j,r in enumerate(reps)}
        values, maximum = score(efp[reps], f, logits[q], heads)
        residual_max = max(residual_max, maximum)
        lo, hi = ref['offsets'][q:q+2]
        buffers['query_65065'].append(ref['global'][lo:hi])
        orders['query_65065'].append(old_orders['global'][lo:hi])
        for name, value in values.items():
            v = np.array([max(value[where[r]] for r in item['representations']) for item in pool['identities']])
            buffers[name].append(v)
            rank = fuse(pool,v,'fp',.10); assert rank[0] == 0
            orders[name].append(rank)
            if name == 'frozen': base_error = max(base_error, float(np.max(abs(v-ref['frozen'][lo:hi]))))
        offsets.append(offsets[-1]+len(pool['identities']))
        if q%64 == 0:
            state('FROZEN_INFERENCE', active_process=True, pid=a.os.getpid(), panel='external512',
                  queries_done=q, queries_total=512, seconds=time.monotonic()-began)
    for tag, arrays in [('external_scores',buffers),('external_orders',orders)]:
        path = C/f'{tag}.npz'
        np.savez_compressed(path, offsets=np.array(offsets), **{name:np.concatenate(v) for name,v in arrays.items()})
        files.append(path)
    counts['external512'] = dict(queries=512, candidate_rows=offsets[-1])
    assert encoder_error < 2e-4, encoder_error
    assert base_error < 1e-8, base_error
    assert residual_max <= 2 and torch.cuda.max_memory_reserved()/1024**3 <= 6
    c.save(C/'SCORE_FREEZE.json', dict(utc=c.utc(), seconds=time.monotonic()-began,
           files={p.name:c.sha(p) for p in files}, counts=counts, no_query_labels_read=True,
           reused_arm='query_65065', encoder_error=encoder_error, baseline_error=base_error,
           maximum_residual=residual_max, peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3))

