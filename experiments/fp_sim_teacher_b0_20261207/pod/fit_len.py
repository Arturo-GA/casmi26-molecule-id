"""FRIGID-BENCH, pod side: token-length model for the sampler (the public archive ships none).
SAFE-encode our own structures exactly as the repository's token_models/token_utils.py does (SAFEConverter with
ignore_stereo, the tokenizer of the sampler) and fit length ~ element counts. Saved as dict(model, features, sigma).

  python fit_len.py SMILES.txt OUT.joblib
"""
import re
import sys

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from sklearn.ensemble import HistGradientBoostingRegressor

RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, '/workspace/frigid/FRIGID/src')
sys.path.insert(0, '/workspace/frigid/FRIGID')
FEATS = ['As', 'B', 'Br', 'C', 'Cl', 'F', 'H', 'I', 'N', 'O', 'P', 'S', 'Se', 'Si']
RX = re.compile(r'([A-Z][a-z]?)(\d*)')


def counts(formula):
    d = {}
    for el, n in RX.findall(formula):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return [d.get(f, 0) for f in FEATS]


def main():
    from safe.converter import SAFEConverter
    from dlm.utils.utils_data import get_tokenizer
    tok = get_tokenizer()
    conv = SAFEConverter(ignore_stereo=True)
    X, y, bad = [], [], 0
    for s in open(sys.argv[1]).read().split():
        try:
            m = Chem.MolFromSmiles(s)
            sf = conv.encoder(s, allow_empty=True)
            n = len(tok.encode(sf))
            X.append(counts(CalcMolFormula(m)))
            y.append(n)
        except Exception:
            bad += 1
    X, y = np.array(X), np.array(y, float)
    idx = np.random.default_rng(0).permutation(len(y))
    tr, te = idx[: int(0.9 * len(y))], idx[int(0.9 * len(y)):]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31).fit(X[tr], y[tr])
    res = y[te] - model.predict(X[te])
    sigma = float(np.std(res))
    joblib.dump(dict(model=model, features=FEATS, sigma=sigma), sys.argv[2])
    print('structures', len(y), '| failed', bad, '| tokens median', float(np.median(y)), 'p95', float(np.percentile(y, 95)), 'max', float(y.max()),
          '| held-out MAE', round(float(np.abs(res).mean()), 2), '| sigma', round(sigma, 2), '| share over 250 tokens', round(float((y > 250).mean()), 4))


if __name__ == '__main__':
    main()
