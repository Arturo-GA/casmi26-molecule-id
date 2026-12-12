"""EXP102 S-2 helper: the COCONUT chemical language model of Tay et al. 2023 (figshare 10.6084/m9.figshare.c.6482266,
coconut_rnn_model.pt; trained on COCONUT, no NIST). Architecture = Skinnider's low-data generative models RNN:
Embedding(V, 128) -> LSTM(128, 512, 3 layers) -> Linear(512, V). The vocabulary is not shipped with the weights, so it
is rebuilt from COCONUT-like SMILES with Skinnider's tokenizer (Br -> R, Cl -> L, bracket atoms as one token) and the
token order is chosen among a few candidate layouts by the lowest NLL on natural products (pick_vocab)."""
import re
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
W = HERE / 'coconut_lm/coconut_rnn_model.pt'


def clean(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


def tokenize(s):
    s = s.replace('Br', 'R').replace('Cl', 'L')
    out = []
    for part in re.split(r'(\[[^\[\]]{1,10}\])', s):
        if part.startswith('['):
            out.append(part)
        else:
            out.extend(list(part))
    return out


class RNN(torch.nn.Module):
    def __init__(self, V):
        super().__init__()
        self.embedding = torch.nn.Embedding(V, 128)
        self.rnn = torch.nn.LSTM(128, 512, num_layers=3, batch_first=True)
        self.decoder = torch.nn.Linear(512, V)

    def forward(self, x):
        h, _ = self.rnn(self.embedding(x))
        return self.decoder(h)


def load():
    sd = torch.load(W, map_location='cpu', weights_only=True)
    m = RNN(sd['embedding.weight'].shape[0])
    m.load_state_dict(sd)
    return m.eval()


def layouts(chars):
    c = sorted(chars)
    yield 'sorted_all', sorted(set(chars) | {'<PAD>', 'SOS', 'EOS'})
    yield 'pad_first', ['<PAD>'] + c + ['SOS', 'EOS']
    yield 'pad_sos_eos_first', ['<PAD>', 'SOS', 'EOS'] + c
    yield 'chars_then_pad_sos_eos', c + ['<PAD>', 'SOS', 'EOS']
    yield 'chars_then_sos_eos_pad', c + ['SOS', 'EOS', '<PAD>']


@torch.no_grad()
def nll(model, vocab, smiles, bs=256):
    """Total and per-token negative log-likelihood of each SMILES (None when a token is out of vocabulary)."""
    idx = {t: i for i, t in enumerate(vocab)}
    seqs, pos = [], []
    for j, s in enumerate(smiles):
        t = tokenize(s) if s else None
        if not t or any(x not in idx for x in t):
            continue
        seqs.append([idx['SOS']] + [idx[x] for x in t] + [idx['EOS']]); pos.append(j)
    tot = np.full(len(smiles), np.nan); per = np.full(len(smiles), np.nan)
    order = np.argsort([len(x) for x in seqs])
    for b in range(0, len(order), bs):
        ch = [seqs[i] for i in order[b:b + bs]]
        L = max(len(x) for x in ch)
        X = torch.full((len(ch), L), idx['<PAD>'], dtype=torch.long)
        for r, x in enumerate(ch):
            X[r, :len(x)] = torch.tensor(x)
        lp = torch.log_softmax(model(X[:, :-1]), -1).gather(2, X[:, 1:, None])[..., 0]
        mask = torch.zeros_like(lp)
        for r, x in enumerate(ch):
            mask[r, :len(x) - 1] = 1
        s = -(lp * mask).sum(1).numpy(); n = mask.sum(1).numpy()
        for r, i in enumerate(order[b:b + bs]):
            tot[pos[i]] = s[r]; per[pos[i]] = s[r] / n[r]
    return tot, per


def pick_vocab(model, smiles_np):
    chars = set()
    for s in smiles_np:
        chars.update(tokenize(s))
    V = model.embedding.weight.shape[0]
    best = None
    for name, voc in layouts(chars):
        if len(voc) != V:
            print(f'  layout {name}: {len(voc)} tokens != {V}', flush=True)
            continue
        _, per = nll(model, voc, smiles_np[:2000])
        sc = float(np.nanmean(per))
        print(f'  layout {name}: per-token NLL {sc:.3f} on {np.isfinite(per).sum()} NPs', flush=True)
        if best is None or sc < best[0]:
            best = (sc, name, voc)
    return best
