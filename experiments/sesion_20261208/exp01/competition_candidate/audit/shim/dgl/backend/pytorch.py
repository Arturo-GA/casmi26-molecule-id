"""dgl.backend.pytorch subset: pad_packed_tensor / pack_padded_tensor (same semantics as DGL)."""
import torch


def pad_packed_tensor(input, lengths, value, l_min=None):
    lengths = torch.as_tensor(lengths, device=input.device).long()
    B = lengths.numel()
    L = int(lengths.max().item()) if B else 0
    if l_min is not None:
        L = max(L, l_min)
    out = input.new_full((B * L,) + tuple(input.shape[1:]), value)
    seg = torch.repeat_interleave(torch.arange(B, device=input.device), lengths)
    pos = torch.arange(input.shape[0], device=input.device) - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
    out[seg * L + pos] = input
    return out.view(B, L, *input.shape[1:])


def pack_padded_tensor(input, lengths):
    lengths = torch.as_tensor(lengths, device=input.device).long()
    B, L = input.shape[0], input.shape[1]
    mask = torch.arange(L, device=input.device)[None, :] < lengths[:, None]
    return input[mask]
