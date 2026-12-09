"""Pure-torch replacements for the torch_scatter functions ms-pred ICEBERG uses."""
import torch


def _expand_index(index, src, dim):
    index = index.long()
    dim = dim % src.dim()
    if index.dim() == 1 and src.dim() > 1:
        shape = [1] * src.dim(); shape[dim] = -1
        index = index.view(shape).expand_as(src)
    elif index.shape != src.shape:
        index = index.expand_as(src)
    return index, dim


def _size(index, src, dim, dim_size):
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() else 0
    shape = list(src.shape); shape[dim] = dim_size
    return shape


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    index, dim = _expand_index(index, src, dim)
    o = src.new_zeros(_size(index, src, dim, dim_size)) if out is None else out
    return o.scatter_add_(dim, index, src)


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    return scatter_add(src, index, dim, out, dim_size)


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    s = scatter_add(src, index, dim, None, dim_size)
    c = scatter_add(torch.ones_like(src), index, dim, None, dim_size).clamp(min=1)
    return s / c


def _scatter_ext(src, index, dim, dim_size, op):
    index, dim = _expand_index(index, src, dim)
    shape = _size(index, src, dim, dim_size)
    o = src.new_zeros(shape)
    o = o.scatter_reduce(dim, index, src, op, include_self=False)
    # arg (index of the extreme element); torch_scatter returns dim_size for empty slots
    hit = (src == o.gather(dim, index))
    pos_shape = [1] * src.dim(); pos_shape[dim] = -1
    pos = torch.arange(src.shape[dim], device=src.device).view(pos_shape).expand_as(src)
    big = src.shape[dim]
    arg = torch.full(shape, big, dtype=torch.long, device=src.device)
    arg = arg.scatter_reduce(dim, index, torch.where(hit, pos, torch.full_like(pos, big)), 'amin', include_self=True)
    return o, arg


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    return _scatter_ext(src, index, dim, dim_size, 'amax')


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    return _scatter_ext(src, index, dim, dim_size, 'amin')


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):
    if reduce in ('sum', 'add'):
        return scatter_add(src, index, dim, out, dim_size)
    if reduce == 'mean':
        return scatter_mean(src, index, dim, out, dim_size)
    if reduce == 'max':
        return scatter_max(src, index, dim, out, dim_size)[0]
    if reduce == 'min':
        return scatter_min(src, index, dim, out, dim_size)[0]
    raise NotImplementedError(reduce)


def scatter_softmax(src, index, dim=-1, dim_size=None):
    index, dim = _expand_index(index, src, dim)
    shape = _size(index, src, dim, dim_size)
    mx = src.new_full(shape, -float('inf')).scatter_reduce(dim, index, src, 'amax', include_self=True)
    e = (src - mx.gather(dim, index)).exp()
    den = src.new_zeros(shape).scatter_add_(dim, index, e)
    return e / den.gather(dim, index)
