"""Queue the pinned CASMI control when one of the two private panel jobs releases its GPU."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
KAGGLE = Path(sys.executable).with_name('kaggle.exe')
EXPECTED = '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
CONTROL = 'jarturo/casmi26-0531-sanpier-control'
PANELS = ('jarturo/casmi26-exp03-base0531-20261207/1',
          'jarturo/casmi26-exp03-ciead-base0531-20261207/1')


def cli(*args):
    result = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, encoding='utf-8',
                            errors='replace', env={**os.environ, 'PYTHONIOENCODING':'utf-8'}, timeout=120)
    return result.returncode, (result.stdout + result.stderr).strip()


def main():
    receipt = ROOT / 'push.json'
    if receipt.exists():
        print(receipt.read_text(), flush=True)
        return
    meta = json.loads((ROOT / 'kernel/kernel-metadata.json').read_text())
    digest = hashlib.sha256((ROOT / 'kernel' / meta['code_file']).read_bytes()).hexdigest()
    if digest != EXPECTED or meta['id'] != CONTROL or not meta['is_private'] or meta['enable_internet']:
        raise ValueError('Unexpected control configuration')
    deadline = dt.datetime(2026,12,14,23,59,tzinfo=dt.timezone.utc)
    last = None
    while dt.datetime.now(dt.timezone.utc) < deadline:
        status = [cli('kernels','status',p) for p in PANELS]
        if status != last:
            print(' | '.join(s.splitlines()[0] if s else str(code) for code,s in status),flush=True)
            last = status
        released = any(code == 0 and re.search(r'KernelWorkerStatus\.(COMPLETE|ERROR|CANCELLED|CANCELED)',s)
                       for code,s in status)
        if released:
            code,s = cli('kernels','push','-p',str(ROOT/'kernel'),'--accelerator','NvidiaTeslaT4','-t','32400')
            if 'Maximum batch GPU session count' in s:
                time.sleep(55)
                continue
            print(s,flush=True)
            version = re.search(r'Kernel version (\d+) successfully pushed',s,re.I)
            if code or not version or CONTROL not in s:
                raise RuntimeError('Inspect Kaggle push before issuing another request')
            record = {'kernel':CONTROL,'version':int(version[1]),'utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                      'source_sha256':digest,'upstream':'sanpier/casmi26-lb-0-531-neural-rank-1-swap/1',
                      'competition_submission':False,'response':s}
            receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
            return
        if any(code and ('403' in s or '401' in s or 'denied' in s.lower()) for code,s in status):
            raise RuntimeError('Inspect Kaggle authentication')
        time.sleep(45)
    raise RuntimeError('Competition deadline reached')


if __name__ == '__main__':
    main()
