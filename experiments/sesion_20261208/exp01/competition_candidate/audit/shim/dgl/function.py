"""Builtin message / reduce functions (subset) for the DGL shim."""
import torch


def _bcast(a, b):
    while b.dim() < a.dim():
        b = b.unsqueeze(-1)
    while a.dim() < b.dim():
        a = a.unsqueeze(-1)
    return a, b


class _Msg:
    def __init__(self, kind, lhs, rhs, out):
        self.kind, self.lhs, self.rhs, self.out = kind, lhs, rhs, out

    def __call__(self, g):
        if self.kind == 'copy_u':
            return g.ndata[self.lhs][g._src]
        if self.kind == 'copy_e':
            return g.edata[self.lhs]
        if self.kind == 'u_mul_e':
            a, b = _bcast(g.ndata[self.lhs][g._src], g.edata[self.rhs])
            return a * b
        if self.kind == 'u_add_e':
            a, b = _bcast(g.ndata[self.lhs][g._src], g.edata[self.rhs])
            return a + b
        if self.kind == 'u_mul_v':
            a, b = _bcast(g.ndata[self.lhs][g._src], g.ndata[self.rhs][g._dst])
            return a * b
        raise NotImplementedError(self.kind)


class _Red:
    def __init__(self, op, msg, out):
        self.op, self.msg, self.out = op, msg, out


def copy_u(u, out):
    return _Msg('copy_u', u, None, out)


copy_src = copy_u


def copy_e(e, out):
    return _Msg('copy_e', e, None, out)


copy_edge = copy_e


def u_mul_e(lhs_field, rhs_field, out):
    return _Msg('u_mul_e', lhs_field, rhs_field, out)


def u_add_e(lhs_field, rhs_field, out):
    return _Msg('u_add_e', lhs_field, rhs_field, out)


def u_mul_v(lhs_field, rhs_field, out):
    return _Msg('u_mul_v', lhs_field, rhs_field, out)


def sum(msg, out):  # noqa: A001
    return _Red('sum', msg, out)


def mean(msg, out):
    return _Red('mean', msg, out)


def max(msg, out):  # noqa: A001
    return _Red('max', msg, out)


def min(msg, out):  # noqa: A001
    return _Red('min', msg, out)
