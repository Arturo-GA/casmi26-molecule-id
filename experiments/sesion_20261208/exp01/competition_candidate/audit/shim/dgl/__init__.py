"""Minimal pure-torch stand-in for the subset of DGL used by ms-pred ICEBERG inference.

Why: official DGL wheels stop at torch 2.3 (conda-forge) / 2.6 (dgl index) and have no sm_120 (RTX 5090) kernels;
Kaggle has no DGL either. ICEBERG only needs homogeneous graphs, batching, node subgraphs, reordering, copy/mul
messages with sum reduction, sum/avg readout. Semantics follow DGL 2.x (edge order = eid order; node_subgraph keeps
edges whose both ends survive, in eid order; reorder_graph 'custom' with edge_permute_algo='src').
"""
from contextlib import contextmanager
import torch

from . import function  # noqa: F401
from . import function as fn  # noqa: F401

NID = '_ID'
EID = '_ID'
__version__ = '0.0-shim'


class _EdgeBatch:
    def __init__(self, g, eids):
        self._g = g
        self._eids = eids
        s, d = g._src, g._dst
        if eids is not None:
            s, d = s[eids], d[eids]
        self._s, self._d = s, d

    @property
    def src(self):
        return {k: v[self._s] for k, v in self._g.ndata.items()}

    @property
    def dst(self):
        return {k: v[self._d] for k, v in self._g.ndata.items()}

    @property
    def data(self):
        if self._eids is None:
            return dict(self._g.edata)
        return {k: v[self._eids] for k, v in self._g.edata.items()}


class DGLGraph:
    is_homogeneous = True
    idtype = torch.int64

    def __init__(self, src, dst, num_nodes=None):
        src = torch.as_tensor(src, dtype=torch.long)
        dst = torch.as_tensor(dst, dtype=torch.long, device=src.device)
        if num_nodes is None:
            num_nodes = int(max(src.max().item() if src.numel() else -1, dst.max().item() if dst.numel() else -1) + 1)
        self._src, self._dst = src, dst
        self._n = int(num_nodes)
        self.ndata = {}
        self.edata = {}
        self._bnn = torch.tensor([self._n], dtype=torch.long, device=src.device)
        self._bne = torch.tensor([src.numel()], dtype=torch.long, device=src.device)

    # ---- basic info
    @property
    def device(self):
        return self._src.device

    def num_nodes(self, ntype=None):
        return self._n

    def number_of_nodes(self):
        return self._n

    def num_edges(self, etype=None):
        return int(self._src.numel())

    def edges(self, form='uv', order='eid'):
        return self._src, self._dst

    def in_degrees(self):
        return torch.bincount(self._dst, minlength=self._n)

    def out_degrees(self):
        return torch.bincount(self._src, minlength=self._n)

    @property
    def batch_size(self):
        return int(self._bnn.numel())

    def batch_num_nodes(self, ntype=None):
        return self._bnn

    def batch_num_edges(self, etype=None):
        return self._bne

    def set_batch_num_nodes(self, v):
        self._bnn = torch.as_tensor(v, dtype=torch.long).to(self.device)

    def set_batch_num_edges(self, v):
        self._bne = torch.as_tensor(v, dtype=torch.long).to(self.device)

    # ---- data movement
    def to(self, device, **kw):
        g = DGLGraph(self._src.to(device), self._dst.to(device), self._n)
        g.ndata = {k: v.to(device) for k, v in self.ndata.items()}
        g.edata = {k: v.to(device) for k, v in self.edata.items()}
        g._bnn = self._bnn.to(device); g._bne = self._bne.to(device)
        return g

    def clone(self):
        g = DGLGraph(self._src, self._dst, self._n)
        g.ndata = dict(self.ndata); g.edata = dict(self.edata)
        g._bnn = self._bnn; g._bne = self._bne
        return g

    @contextmanager
    def local_scope(self):
        nd, ed = self.ndata, self.edata
        self.ndata, self.edata = dict(nd), dict(ed)
        try:
            yield
        finally:
            self.ndata, self.edata = nd, ed

    # ---- computation
    def apply_edges(self, func, edges='__ALL__', etype=None):
        eids = None if (isinstance(edges, str) and edges == '__ALL__') else torch.as_tensor(edges, dtype=torch.long, device=self.device)
        out = func(_EdgeBatch(self, eids))
        E = self.num_edges()
        for k, v in out.items():
            if eids is None:
                self.edata[k] = v
            else:
                if k not in self.edata:
                    self.edata[k] = v.new_zeros((E,) + tuple(v.shape[1:]))
                full = self.edata[k].clone()
                full[eids] = v.to(full.dtype)
                self.edata[k] = full

    def update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        m = message_func(self)                       # (E, ...)
        if reduce_func.op != 'sum' and reduce_func.op != 'mean':
            raise NotImplementedError(reduce_func.op)
        out = m.new_zeros((self._n,) + tuple(m.shape[1:]))
        out.index_add_(0, self._dst, m)
        if reduce_func.op == 'mean':
            deg = torch.bincount(self._dst, minlength=self._n).clamp(min=1).to(m.dtype)
            out = out / deg.view(-1, *([1] * (m.dim() - 1)))
        self.ndata[reduce_func.out] = out
        if apply_node_func is not None:
            raise NotImplementedError

    def subgraph(self, nodes, **kw):
        return node_subgraph(self, nodes)

    def __repr__(self):
        return f'ShimGraph(num_nodes={self._n}, num_edges={self.num_edges()}, batch_size={self.batch_size})'


def graph(data, num_nodes=None, idtype=None, device=None, **kw):
    src, dst = data
    g = DGLGraph(torch.as_tensor(src), torch.as_tensor(dst), num_nodes)
    if device is not None:
        g = g.to(device)
    return g


def batch(graphs, ndata='__ALL__', edata='__ALL__'):
    graphs = list(graphs)
    dev = graphs[0].device
    nn_ = torch.tensor([g.num_nodes() for g in graphs], dtype=torch.long, device=dev)
    off = torch.cumsum(nn_, 0) - nn_
    src = torch.cat([g._src + off[i] for i, g in enumerate(graphs)])
    dst = torch.cat([g._dst + off[i] for i, g in enumerate(graphs)])
    bg = DGLGraph(src, dst, int(nn_.sum().item()))
    keys_n = graphs[0].ndata.keys(); keys_e = graphs[0].edata.keys()
    bg.ndata = {k: torch.cat([g.ndata[k] for g in graphs], 0) for k in keys_n}
    bg.edata = {k: torch.cat([g.edata[k] for g in graphs], 0) for k in keys_e}
    bg._bnn = torch.cat([g._bnn.to(dev) for g in graphs])
    bg._bne = torch.cat([g._bne.to(dev) for g in graphs])
    return bg


def unbatch(g, node_split=None, edge_split=None):
    bnn = g._bnn.tolist(); bne = g._bne.tolist()
    out = []; no = 0; eo = 0
    for n, e in zip(bnn, bne):
        s = g._src[eo:eo + e] - no; d = g._dst[eo:eo + e] - no
        h = DGLGraph(s, d, n)
        h.ndata = {k: v[no:no + n] for k, v in g.ndata.items()}
        h.edata = {k: v[eo:eo + e] for k, v in g.edata.items()}
        out.append(h); no += n; eo += e
    return out


def _seg_ids(counts, device):
    return torch.repeat_interleave(torch.arange(counts.numel(), device=device), counts)


def node_subgraph(g, nodes, store_ids=True, output_device=None, relabel_nodes=True):
    dev = g.device
    nodes = torch.as_tensor(nodes, device=dev)
    if nodes.dtype == torch.bool:
        keep = nodes
        ids = torch.nonzero(keep, as_tuple=True)[0]
    else:
        ids = nodes.long()
        keep = torch.zeros(g._n, dtype=torch.bool, device=dev); keep[ids] = True
    new_of_old = torch.full((g._n,), -1, dtype=torch.long, device=dev)
    new_of_old[ids] = torch.arange(ids.numel(), device=dev)
    emask = keep[g._src] & keep[g._dst]
    eids = torch.nonzero(emask, as_tuple=True)[0]
    sg = DGLGraph(new_of_old[g._src[eids]], new_of_old[g._dst[eids]], int(ids.numel()))
    sg.ndata = {k: v[ids] for k, v in g.ndata.items()}
    sg.edata = {k: v[eids] for k, v in g.edata.items()}
    if store_ids:
        sg.ndata[NID] = ids
        sg.edata[EID] = eids
    # preserve batch information (segment counts of surviving nodes / edges)
    if g.batch_size > 1:
        nseg = _seg_ids(g._bnn, dev)
        eseg = _seg_ids(g._bne, dev)
        sg._bnn = torch.bincount(nseg[ids], minlength=g.batch_size)
        sg._bne = torch.bincount(eseg[eids], minlength=g.batch_size)
    return sg


def reorder_graph(g, node_permute_algo=None, edge_permute_algo='src', store_ids=True, permute_config=None):
    dev = g.device
    if node_permute_algo == 'custom':
        perm = torch.as_tensor(permute_config['nodes_perm'], device=dev).long()
    elif node_permute_algo is None:
        perm = torch.arange(g._n, device=dev)
    else:
        raise NotImplementedError(node_permute_algo)
    new_of_old = torch.empty_like(perm); new_of_old[perm] = torch.arange(perm.numel(), device=dev)
    s = new_of_old[g._src]; d = new_of_old[g._dst]
    if edge_permute_algo == 'src':
        eperm = torch.argsort(s, stable=True)
    elif edge_permute_algo == 'dst':
        eperm = torch.argsort(d, stable=True)
    elif edge_permute_algo is None:
        eperm = torch.arange(s.numel(), device=dev)
    else:
        raise NotImplementedError(edge_permute_algo)
    rg = DGLGraph(s[eperm], d[eperm], g._n)
    rg.ndata = {k: v[perm] for k, v in g.ndata.items()}
    rg.edata = {k: v[eperm] for k, v in g.edata.items()}
    if store_ids:
        rg.ndata[NID] = perm
        rg.edata[EID] = eperm
    rg._bnn = g._bnn; rg._bne = g._bne
    return rg


def _readout(g, x, op):
    seg = _seg_ids(g._bnn, x.device)
    out = x.new_zeros((g.batch_size,) + tuple(x.shape[1:]))
    out.index_add_(0, seg, x)
    if op == 'mean':
        out = out / g._bnn.clamp(min=1).to(x.dtype).view(-1, *([1] * (x.dim() - 1)))
    return out


def sum_nodes(g, feat, weight=None, ntype=None):
    x = g.ndata[feat] if isinstance(feat, str) else feat
    return _readout(g, x, 'sum')


def mean_nodes(g, feat, weight=None, ntype=None):
    x = g.ndata[feat] if isinstance(feat, str) else feat
    return _readout(g, x, 'mean')


def rand_graph(num_nodes, num_edges, **kw):
    src = torch.randint(0, num_nodes, (num_edges,)); dst = torch.randint(0, num_nodes, (num_edges,))
    return DGLGraph(src, dst, num_nodes)


from . import nn  # noqa: E402,F401
from . import backend  # noqa: E402,F401
