"""dgl.nn subset: AvgPooling / SumPooling / GlobalAttentionPooling / expand_as_pair."""
import torch
import torch.nn as _nn


def expand_as_pair(input_, g=None):
    if isinstance(input_, tuple):
        return input_
    return input_, input_


def _seg(graph, device):
    bnn = graph.batch_num_nodes()
    return bnn, torch.repeat_interleave(torch.arange(bnn.numel(), device=device), bnn)


class AvgPooling(_nn.Module):
    def forward(self, graph, feat):
        bnn, seg = _seg(graph, feat.device)
        out = feat.new_zeros((bnn.numel(),) + tuple(feat.shape[1:]))
        out.index_add_(0, seg, feat)
        return out / bnn.clamp(min=1).to(feat.dtype).view(-1, *([1] * (feat.dim() - 1)))


class SumPooling(_nn.Module):
    def forward(self, graph, feat):
        bnn, seg = _seg(graph, feat.device)
        out = feat.new_zeros((bnn.numel(),) + tuple(feat.shape[1:]))
        out.index_add_(0, seg, feat)
        return out


class GlobalAttentionPooling(_nn.Module):
    def __init__(self, gate_nn, feat_nn=None):
        super().__init__()
        self.gate_nn = gate_nn
        self.feat_nn = feat_nn

    def forward(self, graph, feat, get_attention=False):
        bnn, seg = _seg(graph, feat.device)
        gate = self.gate_nn(feat)                               # (N, 1)
        mx = torch.full((bnn.numel(), gate.shape[1]), -float('inf'), device=feat.device, dtype=gate.dtype)
        mx = mx.scatter_reduce(0, seg[:, None].expand_as(gate), gate, 'amax', include_self=True)
        e = torch.exp(gate - mx[seg])
        den = torch.zeros_like(mx).index_add_(0, seg, e)
        a = e / den[seg]
        x = self.feat_nn(feat) if self.feat_nn is not None else feat
        out = x.new_zeros((bnn.numel(),) + tuple(x.shape[1:]))
        out.index_add_(0, seg, a * x)
        return (out, a) if get_attention else out


class GraphConv(_nn.Module):
    def __init__(self, *a, **k):
        raise NotImplementedError('GraphConv not in shim')
