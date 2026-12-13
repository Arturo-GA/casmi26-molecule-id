"""EXP102: get the BODY of the 400 that «competitions submit» returned, not just the status.

The CLI prints «400 Client Error» and swallows the message, so this repeats the same call through the
API object and prints whatever the server actually said. It does NOT retry blindly: if the body says
the day's quota is spent, that is the answer and nothing else should be attempted.
"""
import sys
import traceback

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
F = r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\cartera_c_out\submission.csv'

a = KaggleApi()
a.authenticate()
try:
    r = a.competition_submit(F, 'Cartera C (diagnostico del 400)', COMP)
    print('devolvio:', r)
except Exception as e:
    print('tipo:', type(e).__name__)
    for attr in ('body', 'reason', 'status', 'headers'):
        if hasattr(e, attr):
            print(f'  {attr}: {getattr(e, attr)}')
    resp = getattr(e, 'response', None)
    if resp is not None:
        print('  status_code:', getattr(resp, 'status_code', '?'))
        try:
            print('  text:', resp.text[:1500])
        except Exception:
            pass
    traceback.print_exc(limit=2)
