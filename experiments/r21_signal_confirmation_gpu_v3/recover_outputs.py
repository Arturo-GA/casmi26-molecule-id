"""Read-only recovery of selected Kaggle outputs; bounded, resumable pagination."""
import hashlib
import json
import sys
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

ROOT = Path(__file__).resolve().parent / 'output'
ROOT.mkdir(parents=True, exist_ok=True)
STATE = ROOT / 'recovery_inventory.json'
state = json.loads(STATE.read_text()) if STATE.exists() else dict(names=[], pages=0, complete=False)
if state['complete']:
    print('Inventory already complete; no duplicate request.')
    sys.exit(0)
api = KaggleApi()
api.authenticate()
for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 4):
    request = ApiListKernelSessionOutputRequest()
    request.user_name = 'jarturo'
    request.kernel_slug = 'casmi26-r21-confirm-then-r22-reranker-gpu'
    request.page_size = 500  # Server-documented maximum, returned in HTTP400.
    if state.get('next_page_token'):
        request.page_token = state['next_page_token']
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.list_kernel_session_output(request)
    names = [x.file_name for x in response.files or []]
    for item in response.files or []:
        rel = Path(item.file_name)
        assert not rel.is_absolute() and '..' not in rel.parts
        # No source data, answers, installed libraries or model weights needed.
        wanted = (len(rel.parts) == 1 and rel.suffix in {'.json', '.csv', '.log', '.parquet'})
        wanted |= rel.parts[0] in {'eng', 'ice_work', 'gl_work', 'n1_work'} and rel.suffix in {'.json', '.log', '.py'}
        if not wanted:
            continue
        path = ROOT / rel
        if path.is_file():
            continue
        result = requests.get(item.url, timeout=60)
        if result.status_code != 200:
            raise RuntimeError(f'{rel}: HTTP{result.status_code}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(result.content)
        print('RECOVERED', rel.as_posix(), len(result.content), hashlib.sha256(result.content).hexdigest(), flush=True)
    state['names'].extend(names)
    state['pages'] += 1
    state['next_page_token'] = response.next_page_token
    state['complete'] = not bool(response.next_page_token)
    STATE.write_text(json.dumps(state, indent=2))
    print('PAGE', state['pages'], 'FILES', len(names), 'LAST', names[-1:] or '-', 'DONE', state['complete'], flush=True)
    if state['complete']:
        break
