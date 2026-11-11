"""Fixed-candidate evaluation; truth is used only in metrics, never in weighting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import numpy as np

METRICS = ('mrr25', 'top1', 'top3', 'recall25')

def metric(scores, truth):
    if truth < 0:
        return np.zeros(4)
    before = np.count_nonzero(scores > scores[truth] + 1e-6)
    tied = np.count_nonzero(abs(scores - scores[truth]) <= 1e-6)
    ranks = np.arange(before + 1, before + tied + 1, dtype=float)
    return np.array([np.where(ranks <= 25, 1/ranks, 0).mean(), (ranks == 1).mean(), (ranks <= 3).mean(), (ranks <= 25).mean()])

def summary(metrics):
    return dict(n=len(metrics), **{name: float(metrics[:, i].mean()) for i, name in enumerate(METRICS)})

def contrast(metrics, baseline, groups):
    delta = metrics - baseline
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 4))
    np.add.at(sums, inv, delta)
    rng = np.random.default_rng(46046)
    samples = []
    for _ in range(50):
        ix = rng.integers(len(counts), size=(100, len(counts)))
        samples.append(sums[ix].sum(1) / counts[ix].sum(1)[:, None])
    ci = np.quantile(np.concatenate(samples), [.025, .975], axis=0).T
    return {name: dict(delta=float(delta[:, i].mean()), ci95=ci[i].tolist()) for i, name in enumerate(METRICS)}

def eligible(metrics, baseline):
    m, b = metrics.mean(0), baseline.mean(0)
    return bool(m[1] >= b[1] - .01 and m[3] >= b[3] - .005)

class Panel:
    def __init__(self, name):
        self.name = name
        self.cache = loadz(HERE / f'cache/{name}_candidates.npz')
        self.features = np.load(HERE / f'cache/{name}_features.npy', mmap_mode='r')
        self.views = loadz((R44 if name == 'A' else R45) / 'inputs/views.npz')
        self.counts = np.diff(self.views['offsets'])
        self.uniform = (np.arange(6)[None, :] < self.counts[:, None]) / self.counts[:, None]
        self.baseline = self.evaluate(self.uniform)
    def evaluate(self, weights):
        c = self.cache
        assert weights.shape == self.uniform.shape
        assert np.isfinite(weights).all() and (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(1), 1, atol=2e-6, rtol=0)
        assert np.max(abs(weights[~(np.arange(6)[None, :] < self.counts[:, None])]), initial=0) == 0
        result = np.zeros((len(weights), 4))
        for q, w in enumerate(weights):
            lo, hi = c['offsets'][q:q+2]
            normalized = w.astype(float) / w.astype(float).sum()
            raw = c['raw'][lo:hi] @ normalized - c['penalty'][lo:hi]
            scores = np.full(int(c['group_count'][q]), -np.inf)
            np.maximum.at(scores, c['group_index'][lo:hi], raw)
            result[q] = metric(scores, int(c['truth'][q]))
        return result

def prepare():
    import pandas as pd, pyarrow as pa
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    assert not (HERE / 'CANDIDATE_CACHE_COMPLETE.json').exists()
    start = time.monotonic()
    r35 = e('r35_open_retrieval'); r36 = e('r36_composition_reranking')
    f = loadz(r36 / 'features/internal.npz')
    fp = np.load(r35 / 'catalogue/fingerprints.npy', mmap_mode='r')
    keys = {key: i for i, key in enumerate(read(r35 / 'ranking/identity_keys.json'))}
    identities = pd.read_parquet(R32 / 'data/training_identities.parquet', columns=['key', 'scaffold_group', 'rare'])
    reports = {}
    for name, source in [('A', R44), ('B', R45)]:
        view = loadz(source / 'inputs/views.npz')
        logits = np.load(source / 'predictions/spectral_logits.npy', mmap_mode='r')
        raw, penalties, invs, sizes, truth, offsets = [], [], [], [], [], [0]
        for q, original in enumerate(view['query_indices']):
            lo, hi = f['offsets'][original:original+2]
            vl, vh = view['offsets'][q:q+2]
            bits = np.unpackbits(fp[f['rep_ids'][lo:hi]], axis=1).astype(float)
            score = np.zeros((hi-lo, 6), dtype=float)
            score[:, :vh-vl] = bits @ np.asarray(logits[vl:vh], float).T
            unique, inverse = np.unique(f['keys'][lo:hi], return_inverse=True)
            hit = np.flatnonzero(unique == keys[identities.iloc[view['identity_indices'][q]].key])
            truth.append(int(hit[0]) if len(hit) else -1)
            raw.append(score); penalties.append(16 * f['scale'][original] * f['penalties'][lo:hi, 3])
            invs.append(inverse); sizes.append(len(unique)); offsets.append(offsets[-1] + len(score))
        np.savez_compressed(HERE / f'cache/{name}_candidates.npz', raw=np.concatenate(raw), penalty=np.concatenate(penalties), group_index=np.concatenate(invs),
                            group_count=np.asarray(sizes), truth=np.asarray(truth), offsets=np.asarray(offsets), groups=identities.iloc[view['identity_indices']].scaffold_group.to_numpy(dtype=str),
                            rare=identities.iloc[view['identity_indices']].rare.to_numpy(bool), tims=view['tims'])
        p = Panel(name)
        reference = loadz(source / 'evaluation/metrics.npz')['metrics'][1]
        # Identical chemical/model inputs. Small floating-point batch differences may
        # change tied ranks; use fresh paired control and report any such differences.
        maximum_delta = float(np.max(abs(p.baseline.mean(0) - reference.mean(0))))
        assert maximum_delta <= 1/len(p.baseline), maximum_delta
        reports[name] = dict(uniform=summary(p.baseline), previous_mean=summary(reference), max_metric_difference=maximum_delta,
                             raw_scores='float64 candidate dot frozen single-view logits; no oracle/label-dependent score',
                             sha256=sha(HERE / f'cache/{name}_candidates.npz'))
    save(HERE / 'CANDIDATE_CACHE_COMPLETE.json', dict(utc=utc(),seconds=time.monotonic()-start,panels=reports,sealed_read=False))

if __name__ == '__main__':
    prepare()
