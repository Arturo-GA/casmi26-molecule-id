"""Restricted metadata-only pickle reader; never arbitrary global resolution."""
import collections
import pickle
import pickletools
import numpy as np

class MetadataUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
            ('builtins','set'):set,('builtins','frozenset'):frozenset,('builtins','slice'):slice}
        if (module,name) in allowed:return allowed[module,name]
        if module in ('numpy.core.multiarray','numpy._core.multiarray'):
            if name=='_reconstruct':return np._core.multiarray._reconstruct
            if name=='scalar':return np._core.multiarray.scalar
        if module in ('numpy.core.numeric','numpy._core.numeric') and name=='_frombuffer':return np._core.numeric._frombuffer
        raise pickle.UnpicklingError('Unapproved metadata global: '+module+'.'+name)
    def persistent_load(self,pid):raise pickle.UnpicklingError('Persistent pickle reference refused')

def read_restricted(path):
    counts=collections.Counter()
    with path.open('rb') as f:
        for op,arg,pos in pickletools.genops(f):
            counts[op.name]+=1
            if op.name in ('PERSID','BINPERSID','EXT1','EXT2','EXT4'):raise ValueError('External pickle reference refused')
    with path.open('rb') as f:value=MetadataUnpickler(f).load()
    assert isinstance(value,dict),'Expected plain metadata dictionary'
    return value,dict(counts)
