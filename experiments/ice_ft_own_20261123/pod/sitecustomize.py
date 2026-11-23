# Loaded by every Python process whose PYTHONPATH contains this folder (data-loader and pool workers included):
# Lightning checkpoints of ms-pred store a PosixPath, which torch >= 2.6 refuses to unpickle by default.
import pathlib

try:
    import torch
    torch.serialization.add_safe_globals([pathlib.PosixPath])
except Exception:
    pass
