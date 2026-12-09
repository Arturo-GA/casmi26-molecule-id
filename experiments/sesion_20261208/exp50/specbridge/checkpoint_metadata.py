"""Inspect publication checkpoint architecture without executing pickle globals."""

from argparse import Namespace
from collections import OrderedDict
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import pickle
from struct import unpack_from
from zlib import crc32


SOURCE = Path(__file__).resolve().parent/'source'


class DataFormat:
    pass


class Preprocessor:
    pass


class Uninitialized:
    def __init__(self, *_):
        pass


class MetadataReader(pickle.Unpickler):
    def find_class(self, module, name):
        symbols = {
            ('argparse', 'Namespace'): Namespace,
            ('collections', 'OrderedDict'): OrderedDict,
            ('pathlib', 'PosixPath'): PurePosixPath,
            ('msml.utils.dformats', 'DataFormatA'): DataFormat,
            ('msml.utils.data', 'SpectrumPreprocessor'): Preprocessor,
            ('torch.nn.parameter', 'UninitializedParameter'): Uninitialized,
        }
        if module == 'torch' and name in ('LongStorage', 'FloatStorage', 'DoubleStorage', 'IntStorage'):
            return name
        if module == 'torch._utils' and name in ('_rebuild_tensor_v2', '_rebuild_parameter'):
            return lambda *values: values[:4]
        if (module, name) not in symbols:
            raise pickle.UnpicklingError(f'Unexpected checkpoint metadata class {module}.{name}')
        return symbols[module, name]

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or pid[0] != 'storage':
            raise pickle.UnpicklingError('Unexpected persistent ID in metadata')
        return pid[1:]


def metadata(head, size, expected_crc):
    raw = head.read_bytes()
    header = unpack_from('<4s5H3I2H', raw)
    assert header[0] == b'PK\x03\x04' and header[3] == 0
    start = 30 + header[-1] + header[-2]
    assert raw[30:30 + header[-2]].endswith(b'/data.pkl')
    blob = raw[start:start + size]
    if len(blob) != size or crc32(blob) != expected_crc:
        raise ValueError('Publication metadata checksum differs from ZIP central directory')
    return MetadataReader(BytesIO(blob)).load()


def plain(value):
    if value is None or isinstance(value, (str, bool, float, int)):
        return value
    if isinstance(value, PurePosixPath):
        return str(value)
    if isinstance(value, (DataFormat, Namespace)):
        return {key: plain(v) for key, v in vars(value).items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    raise ValueError(f'Unexpected configuration type {type(value)}')


def main():
    ssl = metadata(SOURCE/'ssl_head.range', 63548, 985648317)
    adapter = metadata(SOURCE/'adapter_head.range', 79652, 1372201670)
    args = plain(ssl['hyper_parameters']['args'])
    weights = adapter['model']
    shapes = {key: None if isinstance(desc, Uninitialized) else desc[2] for key, desc in weights.items()}
    info = dict(ssl_args=args, adapter_args={key: plain(v) for key, v in adapter['args'].items()},
                step=adapter['step'], adapter_shapes=shapes)
    (SOURCE/'checkpoint_protocol.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print('Step', info['step'], 'model tensors', len(shapes), flush=True)


if __name__ == '__main__':
    main()
