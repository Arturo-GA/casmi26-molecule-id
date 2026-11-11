"""Source-only test of the exact packaged chain on Python 3.12 and 3.13.

No numeric execution is claimed when NumPy is unavailable. Its stub rejects
attribute access; only parsing, hashing and compilation may run in this test.
"""
import importlib.util
import json
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
payload = HERE / 'revisions/v2/upload'
sys.path.insert(0, str(payload))
stubbed = importlib.util.find_spec('numpy') is None
if stubbed:
    module = types.ModuleType('numpy')
    def forbidden(name):
        raise RuntimeError('Numeric work forbidden in source-only preflight: ' + name)
    module.__getattr__ = forbidden
    sys.modules['numpy'] = module
from source_preflight import check
result = check(payload)
result['source_only_numpy_import_stub'] = stubbed
receipt = HERE / 'checks' / ('FULL_SOURCE_PREFLIGHT_' + str(sys.version_info.major) + str(sys.version_info.minor) + '.json')
receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': result['status'], 'python': result['python'], 'receipt': str(receipt),
                  'numeric_execution': False, 'data_or_weights_loaded': False}))
