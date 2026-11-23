# ICE-FT, pod side: command-line flags of train_inten.py that reproduce the architecture of a checkpoint.
#   python ckpt_flags.py CKPT        (flags on stdout; everything else on stderr)
import pathlib
import sys

import torch

torch.serialization.add_safe_globals([pathlib.PosixPath])
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
hp = ck.get('hyper_parameters', {})
val = ['hidden_size', 'gnn_layers', 'mlp_layers', 'set_layers', 'frag_set_layers', 'pe_embed_k', 'dropout', 'pool_op', 'mpnn_type', 'loss_fn',
       'root_encode', 'sk_tau', 'ppm_tol', 'learning_rate', 'lr_decay_rate', 'weight_decay']
flg = ['inject_early', 'include_unshifted_mz', 'binned_targs', 'embed_adduct', 'embed_collision', 'embed_instrument', 'embed_elem_group',
       'encode_forms', 'add_hs', 'track_cosine']


def f(k):
    return '--' + k.replace('_', '-')


print(' '.join([f(k) + ' ' + str(hp[k]) for k in val if k in hp] + [f(k) for k in flg if hp.get(k)]))
print('keys', sorted(ck.keys()) if isinstance(ck, dict) else type(ck), file=sys.stderr)
print('other hyper-parameters', {k: v for k, v in hp.items() if k not in val + flg}, '| epoch', ck.get('epoch'), '| step', ck.get('global_step'), file=sys.stderr)
if 'state_dict' in ck:
    sd = ck['state_dict']
    print('parameters', sum(v.numel() for v in sd.values()), '| first keys', list(sd)[:4], file=sys.stderr)
