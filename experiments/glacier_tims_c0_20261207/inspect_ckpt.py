"""C0: lee los hiperparametros y las formas de los tensores de ckpt/glacier.pt sin torch y sin ejecutar su pickle.

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\inspect_ckpt.py

El .pt es un zip de torch; data.pkl se lee con un Unpickler restringido: solo se aceptan las clases de una lista
blanca, reemplazadas por stubs que registran nombre y forma (nunca se importa ni llama codigo del archivo).
Escribe results/ckpt_z.json.
"""
import collections
import io
import json
import pickle
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CK = HERE / 'payload' / 'casmi26-glacier' / 'ckpt' / 'glacier.pt'


class T:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = list(shape), dtype

    def __repr__(self):
        return f'T{self.shape}'


class Storage:
    def __init__(self, dtype):
        self.dtype = dtype


def rebuild_tensor_v2(storage, offset, size, stride, *a):
    return T(size, getattr(storage, 'dtype', '?'))


def rebuild_parameter(data, *a):
    return data


class Dummy:
    def __init__(self, *a, **k):
        self.a, self.k = a, k

    def __setstate__(self, st):
        self.state = st


ALLOWED = {
    ('torch._utils', '_rebuild_tensor_v2'): rebuild_tensor_v2,
    ('torch._utils', '_rebuild_parameter'): rebuild_parameter,
    ('collections', 'OrderedDict'): collections.OrderedDict,
}


class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) in ALLOWED:
            return ALLOWED[(mod, name)]
        if mod == 'torch' and name.endswith('Storage'):
            return name
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        return Storage(pid[1] if isinstance(pid, tuple) and len(pid) > 1 else '?')


z = zipfile.ZipFile(CK)
pk = [n for n in z.namelist() if n.endswith('data.pkl')]
obj = U(io.BytesIO(z.read(pk[0]))).load()
sd = obj['state_dict']
hp = dict(obj.get('hyper_parameters', {}))
shapes = {k: v.shape for k, v in sd.items()}
n_params = sum(int(__import__('math').prod(s)) for s in shapes.values())
rep = dict(top_keys=sorted(obj.keys()), n_tensors=len(sd), n_numel=n_params,
           hyper_parameters={k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else repr(v)) for k, v in hp.items()},
           selected={k: shapes[k] for k in shapes if any(s in k for s in ('adduct', 'instrument', 'embedder', 'collision', 'ce_'))},
           first_keys=list(shapes)[:12])
(HERE / 'results' / 'ckpt_z.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
print(json.dumps(rep, indent=1, default=str))
