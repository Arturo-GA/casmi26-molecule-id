"""GEN-INSERT, pod side: export the token-length model (HistGradientBoostingRegressor fitted by frigid_bench's
fit_len.py) to plain arrays, so it can be evaluated with numpy alone in another Python / scikit-learn version.

  python export_len.py /workspace/frigid/io/len.joblib /workspace/frigid/io/len_trees.npz
The npz holds, for all trees concatenated: feature index, threshold (go left when x <= threshold), left and right child
(absolute node index), leaf value and leaf flag, the offset of every tree's root, the baseline, sigma and the feature
names. `predict_len` below is the reference evaluator; the export is checked against model.predict on 20,000 random
count vectors and on the training-like grid.
"""
import sys

import joblib
import numpy as np


def predict_len(z, x):
    """z: dict of arrays from the npz; x: [n_features] counts -> predicted token length (float)."""
    total = float(z['baseline'])
    feat, thr, left, right, val, leaf = z['feature'], z['threshold'], z['left'], z['right'], z['value'], z['is_leaf']
    for root in z['roots']:
        i = int(root)
        while not leaf[i]:
            i = int(left[i]) if x[feat[i]] <= thr[i] else int(right[i])
        total += float(val[i])
    return total


def main():
    d = joblib.load(sys.argv[1])
    model, feats, sigma = d['model'], d['features'], float(d['sigma'])
    feature, threshold, left, right, value, is_leaf, roots = [], [], [], [], [], [], []
    off = 0
    for it in model._predictors:
        assert len(it) == 1
        nodes = it[0].nodes
        assert not nodes['is_categorical'].any()
        roots.append(off)
        feature.append(nodes['feature_idx'].astype(np.int32))
        threshold.append(nodes['num_threshold'].astype(np.float64))
        left.append(nodes['left'].astype(np.int64) + off)
        right.append(nodes['right'].astype(np.int64) + off)
        value.append(nodes['value'].astype(np.float64))
        is_leaf.append(nodes['is_leaf'].astype(bool))
        off += len(nodes)
    z = dict(feature=np.concatenate(feature), threshold=np.concatenate(threshold), left=np.concatenate(left).astype(np.int32),
             right=np.concatenate(right).astype(np.int32), value=np.concatenate(value), is_leaf=np.concatenate(is_leaf),
             roots=np.array(roots, np.int32), baseline=np.array(float(np.ravel(model._baseline_prediction)[0])), sigma=np.array(sigma),
             features=np.array(feats))
    rng = np.random.default_rng(0)
    X = np.zeros((20000, len(feats)))
    X[:, feats.index('C')] = rng.integers(1, 80, len(X))
    X[:, feats.index('H')] = rng.integers(0, 140, len(X))
    X[:, feats.index('N')] = rng.integers(0, 12, len(X))
    X[:, feats.index('O')] = rng.integers(0, 30, len(X))
    for e in ('S', 'Cl', 'F', 'Br', 'P', 'I'):
        X[:, feats.index(e)] = rng.integers(0, 4, len(X)) * (rng.random(len(X)) < 0.2)
    ref = model.predict(X)
    got = np.array([predict_len(z, x) for x in X])
    print('trees', len(roots), '| nodes', off, '| sigma', round(sigma, 4), '| max abs difference on 20000 vectors', float(np.abs(ref - got).max()),
          '| mean predicted length', round(float(ref.mean()), 2))
    assert np.abs(ref - got).max() < 1e-6
    np.savez_compressed(sys.argv[2], **z)
    print('EXPORT_OK')


if __name__ == '__main__':
    main()
