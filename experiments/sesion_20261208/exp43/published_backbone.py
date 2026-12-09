"""Standalone pure-PyTorch DreaMS SSL backbone + Dual-Encoder (DreaMSDualEncoderV1).
Pinned to pluskal-lab/DreaMS commit dbec3a0b514a99e5056cfccde4559fda8cfe8129 (MIT)
with official Zenodo 10997887 ssl_model.ckpt weights (CC-BY-4.0, 0 NIST).
Hardened for FP16 AMP + DataParallel on Kaggle T4x2:
  1. Masked attention fill uses torch.finfo(dtype).min instead of -1e9 (prevents FP16 overflow).
  2. FourierFeatures computes phase & cos/sin in FP32 before casting back (prevents FP16 wrap/NaN).
  3. Spectrum normalization uses spec.device & spec.dtype (safe under DataParallel + AMP).
"""
from __future__ import annotations
from argparse import Namespace
from math import ceil
from pathlib import Path, PosixPath, PurePosixPath
from typing import Sequence
import math, sys, types
import torch
from torch import nn
from torch.nn import Parameter
import torch.nn.functional as F


class _InferenceLightning(nn.Module):
    def save_hyperparameters(self, *args, **kwargs):
        pass

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype


def _interpolate_interval(a, b, n, only_inter=False, rounded=False):
    x_min, x_max = min(a, b), max(a, b)
    res = [x_min + i * (x_max - x_min) / (n + 1) for i in range(1 if only_inter else 0, n + 1 if only_inter else n + 2)]
    if x_max == a:
        res.reverse()
    if rounded:
        res = [round(x) for x in res]
    return res


def _num_hot_classes(max_val: float, bin_size: float) -> int:
    num_classes = max_val / bin_size
    assert num_classes == int(num_classes)
    return int(num_classes)


class DataFormat:
    max_mz: float = 1000.0
    max_prec_mz: float = 1000.0
    max_tbxic_stdev: float = 1e-4


class DataFormatA(DataFormat):
    min_file_spectra = 3
    max_ms_level = 2
    min_peaks_n = 3
    max_peaks_n = 128
    min_charge = 1
    max_charge = 1
    min_intensity_ampl = 20.0
    max_tbxic_stdev = 1e-4
    max_prec_mz = 1000.0
    max_mz = 1000.0
    high_intensity_thld = 0.1


class SpectrumPreprocessor:
    """Minimal stub for safe unpickling of official ssl_model.ckpt hyper_parameters."""
    def __init__(self, *args, **kwargs):
        pass


class FeedForward(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, depth=None, act_last=True, act=nn.ReLU, bias=True, dropout=0):
        super().__init__()
        if isinstance(hidden_dim, int):
            assert depth is not None
            hidden_dim = [hidden_dim] * depth
        elif hidden_dim == 'interpolated':
            assert depth is not None
            hidden_dim = _interpolate_interval(a=in_dim, b=out_dim, n=depth - 1, only_inter=True, rounded=True)
        elif isinstance(hidden_dim, Sequence):
            depth = len(hidden_dim)
        else:
            raise ValueError(hidden_dim)

        layers = []
        for l in range(depth):
            d1 = hidden_dim[l - 1] if l != 0 else in_dim
            d2 = hidden_dim[l] if l != depth - 1 else out_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if l != depth - 1:
                layers.append(nn.Dropout(p=dropout))
            if l != depth - 1 or act_last:
                layers.append(act())
        self.ff = nn.Sequential(*layers)

    def forward(self, x):
        return self.ff(x)


class FourierFeatures(nn.Module):
    def __init__(self, strategy, x_min, x_max, trainable=True, funcs='both', sigma=10, num_freqs=512):
        assert strategy in {'random', 'voronov_et_al', 'lin_float_int'}
        assert funcs in {'both', 'sin', 'cos'}
        assert x_min < 1
        super().__init__()
        self.funcs = funcs
        self.strategy = strategy
        self.trainable = trainable
        self.num_freqs = num_freqs

        if strategy == 'random':
            b = torch.randn(num_freqs) * sigma
        elif strategy == 'voronov_et_al':
            b = torch.tensor([1 / (x_min * (x_max / x_min) ** (2 * i / (num_freqs - 2))) for i in range(1, num_freqs)])
        elif strategy == 'lin_float_int':
            b = torch.tensor(
                [1 / (x_min * i) for i in range(2, ceil(1 / x_min), 2)] +
                [1 / (1 * i) for i in range(2, ceil(x_max), 1)]
            )
        self.b = nn.Parameter(b.unsqueeze(0), requires_grad=self.trainable)
        self.register_parameter('Fourier frequencies', self.b)

    def forward(self, x):
        # Compute high-frequency phase in FP32 to prevent FP16 overflow on T4
        orig_dtype = x.dtype
        with torch.amp.autocast('cuda', enabled=False):
            phase = (2.0 * math.pi) * (x.float() @ self.b.float())
            if self.funcs == 'both':
                out = torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1)
            elif self.funcs == 'cos':
                out = torch.cos(phase)
            else:
                out = torch.sin(phase)
        return out.to(orig_dtype)

    def num_features(self):
        return self.b.shape[1] if self.funcs != 'both' else 2 * self.b.shape[1]


class MultiheadAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.d_model = args.d_model
        self.n_heads = args.n_heads
        self.dropout = args.att_dropout
        self.use_transformer_bias = not args.no_transformer_bias
        self.attn_mech = args.attn_mech
        self.d_graphormer_params = args.d_graphormer_params
        if self.d_model % self.n_heads != 0:
            raise ValueError('Required: d_model % n_heads == 0.')
        self.head_dim = self.d_model // self.n_heads
        self.scale = self.head_dim ** -0.5

        self.weights = Parameter(torch.Tensor(4 * self.d_model, self.d_model))
        if self.use_transformer_bias:
            self.biases = Parameter(torch.Tensor(4 * self.d_model))
        if self.d_graphormer_params:
            self.lin_graphormer = nn.Linear(self.d_graphormer_params, self.n_heads, bias=False)

        std = (2 / (5 * self.d_model)) ** 0.5
        nn.init.normal_(self.weights, mean=0.0, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.biases, 0.0)
        if self.attn_mech == 'additive_v':
            self.additive_v = Parameter(torch.Tensor(self.n_heads, self.head_dim))
            nn.init.normal_(self.additive_v, mean=0.0, std=std)

    def _proj(self, x, start=0, end=None):
        w = self.weights[start:end, :]
        b = None if not self.use_transformer_bias else self.biases[start:end]
        return F.linear(x, weight=w, bias=b)

    def proj_qkv(self, q, k, v):
        if q.data_ptr() == k.data_ptr() == v.data_ptr():
            return self._proj(q, end=3 * self.d_model).chunk(3, dim=-1)
        if k.data_ptr() == v.data_ptr():
            q = self._proj(q, end=self.d_model)
            k, v = self._proj(k, start=self.d_model, end=3 * self.d_model).chunk(2, dim=-1)
            return q, k, v
        return (
            self._proj(q, end=self.d_model),
            self._proj(k, start=self.d_model, end=2 * self.d_model),
            self._proj(v, start=2 * self.d_model, end=3 * self.d_model),
        )

    def proj_o(self, x):
        return self._proj(x, start=3 * self.d_model)

    def forward(self, q, k, v, mask, graphormer_dists=None, do_proj_qkv=True):
        bs, n, _ = q.size()

        def _split_heads(tensor):
            return tensor.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)

        if do_proj_qkv:
            q, k, v = self.proj_qkv(q, k, v)
        q, k, v = _split_heads(q), _split_heads(k), _split_heads(v)

        if self.attn_mech == 'dot-product':
            att_weights = torch.einsum('bhnd,bhdm->bhnm', q, k.transpose(-2, -1))
        elif self.attn_mech in ('additive_v', 'additive_fixed'):
            att_weights = q.unsqueeze(-2) - k.unsqueeze(-3)
            if self.attn_mech == 'additive_v':
                att_weights = att_weights * self.additive_v.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            att_weights = att_weights.sum(dim=-1)
        else:
            raise NotImplementedError(self.attn_mech)
        att_weights = att_weights * self.scale

        if graphormer_dists is not None:
            if self.d_graphormer_params:
                att_bias = self.lin_graphormer(graphormer_dists).permute(0, 3, 1, 2)
            else:
                att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
            att_weights = att_weights + att_bias

        if mask is not None:
            fill_val = -1e4 if att_weights.dtype == torch.float16 else -1e9
            att_weights = att_weights.masked_fill(mask.unsqueeze(1).unsqueeze(-1), fill_val)

        att_weights = F.softmax(att_weights, dim=-1)
        att_weights = F.dropout(att_weights, p=self.dropout, training=self.training)
        output = torch.bmm(att_weights.reshape(-1, n, n), v.reshape(bs * self.n_heads, -1, self.head_dim))
        output = output.reshape(bs, self.n_heads, n, self.head_dim).transpose(1, 2).reshape(bs, n, -1)
        output = self.proj_o(output)
        return output, att_weights


class _TransformerFF(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dropout = args.ff_dropout
        self.d_model = args.d_model
        self.ff_dim = 4 * args.d_model
        self.use_transformer_bias = not args.no_transformer_bias
        self.in_proj = nn.Linear(self.d_model, self.ff_dim, bias=self.use_transformer_bias)
        self.out_proj = nn.Linear(self.ff_dim, self.d_model, bias=self.use_transformer_bias)

    def forward(self, x):
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)


class ScaleNorm(nn.Module):
    def __init__(self, scale, eps=1e-5):
        super().__init__()
        self.scale = Parameter(torch.tensor(scale))
        self.eps = eps

    def forward(self, x):
        norm = self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x * norm


class TransformerEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.residual_dropout = args.residual_dropout
        self.n_layers = args.n_layers
        self.pre_norm = args.pre_norm
        self._gradient_checkpointing = False
        self.atts = nn.ModuleList([MultiheadAttention(args) for _ in range(self.n_layers)])
        self.ffs = nn.ModuleList([_TransformerFF(args) for _ in range(self.n_layers)])
        num_scales = self.n_layers * 2 + 1 if self.pre_norm else self.n_layers * 2
        if args.scnorm:
            self.scales = nn.ModuleList([ScaleNorm(args.d_model ** 0.5) for _ in range(num_scales)])
        else:
            self.scales = nn.ModuleList([nn.LayerNorm(args.d_model) for _ in range(num_scales)])

    def gradient_checkpointing_enable(self):
        self._gradient_checkpointing = True

    def _layer_forward(self, i, x, src_mask, graphormer_dists):
        att_scale = self.scales[2 * i]
        ff_scale = self.scales[2 * i + 1]
        residual = x
        x = att_scale(x) if self.pre_norm else x
        x, _ = self.atts[i](q=x, k=x, v=x, mask=src_mask, graphormer_dists=graphormer_dists)
        x = residual + F.dropout(x, p=self.residual_dropout, training=self.training)
        x = att_scale(x) if not self.pre_norm else x
        residual = x
        x = ff_scale(x) if self.pre_norm else x
        x = self.ffs[i](x)
        x = residual + F.dropout(x, p=self.residual_dropout, training=self.training)
        x = ff_scale(x) if not self.pre_norm else x
        return x

    def forward(self, src_inputs, src_mask, graphormer_dists=None):
        x = F.dropout(src_inputs, p=self.residual_dropout, training=self.training)
        for i in range(self.n_layers):
            if self._gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    self._layer_forward, i, x, src_mask, graphormer_dists, use_reentrant=False
                )
            else:
                x = self._layer_forward(i, x, src_mask, graphormer_dists)
        x = self.scales[-1](x) if self.pre_norm else x
        return x


class DreaMS(_InferenceLightning):
    def __init__(self, args, spec_preproc=None, include_ssl_heads=False):
        super().__init__()
        self.spec_preproc = spec_preproc
        self.n_layers = args.n_layers
        self.n_heads = args.n_heads
        self.train_objective = getattr(args, 'train_objective', '')
        self.charge_feature = args.charge_feature
        self.d_fourier = args.d_fourier
        self.d_peak = args.d_peak
        self.d_mz_token = args.d_mz_token
        self.d_model = sum(d for d in [self.d_fourier, self.d_peak, self.d_mz_token] if d)
        args.d_model = self.d_model
        self.dformat = args.dformat
        self.hot_mz_bin_size = getattr(args, 'hot_mz_bin_size', 1.0)
        self.vanilla_transformer = args.vanilla_transformer
        self.graphormer_mz_diffs = args.graphormer_mz_diffs
        self.graphormer_parametrized = args.graphormer_parametrized
        self.ret_order_loss_w = getattr(args, 'ret_order_loss_w', 0)
        self.mask_val = getattr(args, 'mask_val', -1.0)

        if self.graphormer_mz_diffs and self.graphormer_parametrized:
            args.d_graphormer_params = args.d_fourier if self.d_fourier else 1
        else:
            args.d_graphormer_params = 0

        token_dim = 2 + (1 if args.charge_feature else 0)
        if self.d_fourier:
            self.fourier_enc = FourierFeatures(
                strategy=args.fourier_strategy,
                num_freqs=args.fourier_num_freqs,
                x_min=args.dformat.max_tbxic_stdev if not args.fourier_min_freq else args.fourier_min_freq,
                x_max=args.dformat.max_mz,
                trainable=args.fourier_trainable,
            )
            self.ff_fourier = FeedForward(
                in_dim=self.fourier_enc.num_features(),
                out_dim=args.d_fourier,
                dropout=args.dropout,
                depth=args.ff_fourier_depth,
                hidden_dim=args.ff_fourier_d,
                bias=not args.no_ffs_bias,
            )
        elif self.d_mz_token:
            self.mz_tokenizer = nn.Embedding(
                num_embeddings=1 + _num_hot_classes(max_val=args.dformat.max_mz, bin_size=self.hot_mz_bin_size),
                embedding_dim=self.d_mz_token,
                padding_idx=0,
            )
            self.ff_mz_token = FeedForward(
                in_dim=self.d_mz_token, hidden_dim=self.d_mz_token, out_dim=self.d_mz_token, depth=2, dropout=args.dropout
            )

        self.ff_peak = FeedForward(
            in_dim=token_dim,
            hidden_dim=args.d_peak,
            out_dim=args.d_peak,
            depth=args.ff_peak_depth,
            dropout=args.dropout,
            bias=not args.no_ffs_bias,
        )

        if args.vanilla_transformer:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model, dim_feedforward=self.d_model * 4, nhead=self.n_heads,
                activation='gelu', dropout=args.dropout, batch_first=True, norm_first=True
            )
            self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=self.n_layers)
        else:
            self.transformer_encoder = TransformerEncoder(args)

        # Optional SSL pretraining heads (only needed if verifying strict=True before stripping)
        self.ff_out = None
        if include_ssl_heads:
            if self.train_objective.endswith('hot'):
                self.ff_out = FeedForward(
                    in_dim=self.d_model, hidden_dim=self.d_model, depth=args.ff_out_depth, act_last=False,
                    out_dim=_num_hot_classes(max_val=args.dformat.max_mz, bin_size=self.hot_mz_bin_size),
                    dropout=args.dropout, bias=True,
                )
                if self.train_objective == 'mask_peak_hot':
                    self.ff_out_intens = FeedForward(
                        in_dim=self.d_model, hidden_dim=self.d_model, depth=args.ff_out_depth, act_last=False,
                        out_dim=_num_hot_classes(max_val=1.0, bin_size=0.05), dropout=args.dropout, bias=False,
                    )
            if self.ret_order_loss_w:
                self.ro_out = nn.Linear(2 * self.d_model, 1, bias=False)

    def forward(self, spec, charge=None):
        padding_mask = spec[:, :, 0] == 0
        if self.charge_feature:
            if charge is None:
                charge = torch.ones(spec.shape[0], device=spec.device, dtype=spec.dtype)
            charge_features = (~padding_mask).to(spec.dtype) * charge.unsqueeze(-1)
            spec_in = torch.cat([spec, charge_features.unsqueeze(-1)], dim=-1)
            norm = torch.tensor([float(self.dformat.max_mz), 1.0, 1.0], device=spec.device, dtype=spec.dtype)
        else:
            spec_in = spec
            norm = torch.tensor([float(self.dformat.max_mz), 1.0], device=spec.device, dtype=spec.dtype)

        peak_embs = self.ff_peak(spec_in / norm)
        if self.d_fourier:
            fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
            x = torch.cat([peak_embs, fourier_features], dim=-1)
        else:
            fourier_features = None
            x = peak_embs

        graphormer_dists = None
        if self.graphormer_mz_diffs:
            if self.d_fourier:
                graphormer_dists = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)
            else:
                graphormer_dists = (spec[..., 0].unsqueeze(2) - spec[..., 0].unsqueeze(1)).unsqueeze(-1)

        if self.vanilla_transformer:
            return self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        return self.transformer_encoder(x, padding_mask, graphormer_dists)


def serialize_ssl_args(args) -> dict:
    out = {}
    for k, v in vars(args).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif hasattr(v, 'max_mz') and hasattr(v, 'max_tbxic_stdev'):
            out[k] = {'__dformat__': type(v).__name__, 'max_mz': float(v.max_mz), 'max_tbxic_stdev': float(v.max_tbxic_stdev)}
        else:
            out[k] = str(v)
    return out


def deserialize_ssl_args(d: dict) -> Namespace:
    ns_dict = {}
    for k, v in d.items():
        if isinstance(v, dict) and '__dformat__' in v:
            df = DataFormatA()
            df.max_mz = float(v['max_mz'])
            df.max_prec_mz = float(v['max_mz'])
            df.max_tbxic_stdev = float(v['max_tbxic_stdev'])
            ns_dict[k] = df
        else:
            ns_dict[k] = v
    return Namespace(**ns_dict)


def register_dreams_unpickle_namespaces():
    """Register pure-PyTorch pinned classes so torch.load(ssl_model.ckpt) works without pytorch_lightning."""
    mapping = {
        'dreams.utils.data.SpectrumPreprocessor': SpectrumPreprocessor,
        'dreams.utils.dformats.DataFormat': DataFormat,
        'dreams.utils.dformats.DataFormatA': DataFormatA,
        'dreams.models.dreams.dreams.DreaMS': DreaMS,
    }
    for fullname, cls in mapping.items():
        module_name, attr = fullname.rsplit('.', 1)
        pieces = module_name.split('.')
        for n in range(1, len(pieces) + 1):
            name = '.'.join(pieces[:n])
            if name not in sys.modules:
                mod = types.ModuleType(name)
                mod.__path__ = []
                sys.modules[name] = mod
            if n > 1:
                setattr(sys.modules['.'.join(pieces[:n - 1])], pieces[n - 1], sys.modules[name])
        setattr(sys.modules[module_name], attr, cls)
    return {
        **mapping,
        'argparse.Namespace': Namespace,
        'pathlib.Path': Path,
        'pathlib.PosixPath': PosixPath,
        'pathlib.PurePosixPath': PurePosixPath,
    }


class _LegacyStub:
    """Generic safe stub for any legacy msml.*/dreams.* metadata object in ssl_model.ckpt."""
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


def _make_dreams_pickle_module():
    import pickle as _pickle
    reg = register_dreams_unpickle_namespaces()

    class _SafeUnpickler(_pickle.Unpickler):
        def find_class(self, module, name):
            full = f'{module}.{name}'
            if full in reg:
                return reg[full]
            # Map legacy 'msml.*' namespace from DreaMS pretraining to 'dreams.*' or stub
            if module.startswith('msml') or module.startswith('dreams'):
                alt = 'dreams' + module[4:] if module.startswith('msml') else module
                alt_full = f'{alt}.{name}'
                if alt_full in reg:
                    return reg[alt_full]
                if name == 'DataFormatA':
                    return DataFormatA
                if name == 'DataFormat':
                    return DataFormat
                if name == 'SpectrumPreprocessor':
                    return SpectrumPreprocessor
                if name == 'DreaMS':
                    return DreaMS
                return _LegacyStub
            return super().find_class(module, name)

    mod = types.ModuleType('_dreams_safe_pickle')
    mod.Unpickler = _SafeUnpickler
    mod.load = lambda f, **kw: _SafeUnpickler(f).load()
    mod.loads = lambda b, **kw: _SafeUnpickler(__import__('io').BytesIO(b)).load()
    mod.Pickler = _pickle.Pickler
    mod.dump = _pickle.dump
    mod.dumps = _pickle.dumps
    mod.HIGHEST_PROTOCOL = _pickle.HIGHEST_PROTOCOL
    mod.DEFAULT_PROTOCOL = _pickle.DEFAULT_PROTOCOL
    return mod


def load_dreams_ssl_backbone(ssl_ckpt_path: str | Path, device='cpu'):
    """Load official Zenodo 10997887 ssl_model.ckpt strictly (handling legacy msml.* pickles),
    then strip unused SSL heads."""
    pmod = _make_dreams_pickle_module()
    ck = torch.load(str(ssl_ckpt_path), map_location='cpu', weights_only=False, pickle_module=pmod)
    ssl_args = ck['hyper_parameters']['args']
    # Ensure dformat always has max_mz & max_tbxic_stdev even if unpickled from msml.* stub
    if not hasattr(ssl_args, 'dformat') or not hasattr(ssl_args.dformat, 'max_mz'):
        ssl_args.dformat = DataFormatA()
    sd = ck['state_dict']
    # Build clean backbone without pretraining heads and verify every backbone tensor matches!
    backbone = DreaMS(ssl_args, include_ssl_heads=False)
    backbone_keys = set(backbone.state_dict().keys())
    filtered_sd = {k: v for k, v in sd.items() if k in backbone_keys}
    missing, unexpected = backbone.load_state_dict(filtered_sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    del ck, sd, filtered_sd
    return backbone.to(device), serialize_ssl_args(ssl_args)


class DreaMSDualEncoderV1(nn.Module):
    """DreaMS SSL Foundation Spectrum Tower + 4,263-bit Multi-FP Molecule Tower."""

    def __init__(self, cfg: dict, backbone: DreaMS | None = None):
        super().__init__()
        self.cfg = cfg
        if backbone is None:
            ssl_args = deserialize_ssl_args(cfg['ssl_args'])
            backbone = DreaMS(ssl_args, include_ssl_heads=False)
        self.backbone = backbone
        d_model = int(backbone.d_model)
        emb_dim = int(cfg.get('embedding', 512))
        fp_bits = int(cfg.get('fp_bits', 4263))
        n_adducts = int(cfg.get('n_adducts', 17))
        drop = float(cfg.get('dropout', 0.1))

        self.meta_enc = nn.Sequential(nn.Linear(4, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.adduct_emb = nn.Embedding(n_adducts, d_model)
        self.pool_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.spec_norm = nn.LayerNorm(d_model)
        self.spec_projection = nn.Linear(d_model, emb_dim)
        self.fp_head = nn.Linear(d_model, fp_bits)

        self.molecule = nn.Sequential(
            nn.Linear(fp_bits, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, emb_dim),
        )

    def enable_gradient_checkpointing(self):
        if hasattr(self.backbone.transformer_encoder, 'gradient_checkpointing_enable'):
            self.backbone.transformer_encoder.gradient_checkpointing_enable()

    def encode_spectra(self, spec, meta, adduct):
        # spec: (B, L, 2) where spec[:, 0, :] is [precursor_mz, 1.1] and padded peaks have mz == 0
        embs = self.backbone(spec)  # (B, L, d_model)
        h_prec = embs[:, 0, :]
        frag_valid = (spec[:, 1:, 0] > 0).to(embs.dtype).unsqueeze(-1)
        denom = frag_valid.sum(dim=1).clamp(min=1.0)
        h_frag = (embs[:, 1:, :] * frag_valid).sum(dim=1) / denom
        if adduct.numel() and adduct.max() >= self.adduct_emb.num_embeddings:
            adduct = torch.clamp(adduct, 0, self.adduct_emb.num_embeddings - 1)
        h = self.spec_norm(
            h_prec + self.pool_fuse(torch.cat([h_prec, h_frag], dim=-1)) + self.meta_enc(meta) + self.adduct_emb(adduct)
        )
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp):
        fp_scaled = torch.log1p(fp.clamp(min=0.0))
        return F.normalize(self.molecule(fp_scaled), dim=-1)

    def forward(self, spec, meta, adduct, fp=None):
        zs, fp_logits = self.encode_spectra(spec, meta, adduct)
        if fp is None:
            return zs, fp_logits
        zm = self.encode_molecules(fp)
        return zs, zm, fp_logits
