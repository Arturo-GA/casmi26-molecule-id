"""RunPod pods from the command line. Standard library only.

The API key is read from the RUNPOD_API_KEY environment variable (set by Arturo, outside this repository) and is never
printed or written. Without the key every command still works in rehearsal mode: it prints the request it WOULD send.
Nothing is created unless --yes is given.

usage (PowerShell):
  .venv\\Scripts\\python.exe -I -X utf8 tools\\runpod\\rp.py gpus [--min-vram 16]
  .venv\\Scripts\\python.exe -I -X utf8 tools\\runpod\\rp.py create --name casmi-job --gpu "NVIDIA GeForce RTX 4090" ^
        --image runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 --hours 2 [--cloud COMMUNITY] [--disk 60] [--volume 0]
        [--env KEY=VALUE ...] [--cmd "sleep infinity"] [--price 0.34] [--yes]
  .venv\\Scripts\\python.exe -I -X utf8 tools\\runpod\\rp.py list | get POD_ID | stop POD_ID | terminate POD_ID --yes | reap [--yes]

Cost guard: `create` needs --hours; the pod and its deadline go to tools/runpod/pods_ledger.json and `reap` terminates
every ledger pod past its deadline. RunPod documents no time-based auto-stop, so `reap` (or `terminate`) must be run.
Field names follow the REST v2 reference read on 2026-11-23 (docs.runpod.io/api-reference-v2); the live calls have
not been exercised from this machine yet: the first real use must start with `gpus` and a short `create`.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = 'https://api.runpod.io/v2'
LEDGER = Path(__file__).resolve().parent / 'pods_ledger.json'


def now():
    return datetime.now(timezone.utc)


def call(method, path, body=None, send=True):
    key = os.environ.get('RUNPOD_API_KEY', '')
    if not key or not send:
        print(f'[rehearsal{"" if key else ", no RUNPOD_API_KEY"}] {method} {BASE}{path}')
        if body is not None:
            print(json.dumps(body, indent=2))
        return None
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        print(f'HTTP {e.code} on {method} {path}: {e.read().decode()[:400]}')
        sys.exit(1)


def ledger():
    return json.loads(LEDGER.read_text(encoding='utf-8')) if LEDGER.is_file() else []


def save(rows):
    LEDGER.write_text(json.dumps(rows, indent=1), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gpus')
    g.add_argument('--min-vram', type=int, default=16)
    c = sub.add_parser('create')
    c.add_argument('--name', required=True)
    c.add_argument('--gpu', required=True, help='exact id string from `gpus`, e.g. "NVIDIA GeForce RTX 4090"')
    c.add_argument('--image', required=True)
    c.add_argument('--hours', type=float, required=True, help='deadline for `reap`; also the base of the cost estimate')
    c.add_argument('--cloud', default='COMMUNITY', choices=['COMMUNITY', 'SECURE'])
    c.add_argument('--disk', type=int, default=60, help='container disk in GB (erased when the pod stops)')
    c.add_argument('--volume', type=int, default=0, help='host-local persistent volume in GB mounted at /workspace (0 = none)')
    c.add_argument('--env', action='append', default=[], help='KEY=VALUE (never put secrets on the command line)')
    c.add_argument('--cmd', dest='start_cmd', default='sleep infinity')      # dest: 'cmd' is the sub-command itself
    c.add_argument('--price', type=float, default=None, help='USD per hour, for the estimate when the catalogue was not read')
    c.add_argument('--yes', action='store_true')
    sub.add_parser('list')
    for name in ('get', 'stop'):
        p = sub.add_parser(name)
        p.add_argument('pod')
    t = sub.add_parser('terminate')
    t.add_argument('pod')
    t.add_argument('--yes', action='store_true')
    r = sub.add_parser('reap')
    r.add_argument('--yes', action='store_true')
    a = ap.parse_args()

    if a.cmd == 'gpus':
        out = call('GET', '/catalog/gpus?include=AVAILABILITY&product=POD')
        if out is None:
            return
        rows = out if isinstance(out, list) else out.get('gpus', out.get('data', []))
        for x in sorted(rows, key=lambda x: (x.get('price') or {}).get('community') or 9e9):
            if (x.get('memory') or 0) >= a.min_vram:
                pr = x.get('price') or {}
                print(f"{x.get('id', ''):38s} {x.get('memory', '?'):>3} GB | community {pr.get('community')} | secure {pr.get('secure')}")
    elif a.cmd == 'create':
        body = dict(name=a.name, image=a.image, gpu=dict(id=a.gpu, count=1), cloud=a.cloud, disk=a.disk, ports=['22/tcp'],
                    env=dict(kv.split('=', 1) for kv in a.env), args=a.start_cmd, startSsh=True)
        if a.volume:
            body['mounts'] = dict(persistent=dict(size=a.volume, path='/workspace'))
        est = None if a.price is None else round(a.price * a.hours, 2)
        print(f'deadline in {a.hours} h' + ('' if est is None else f' | compute estimate up to {est} USD at {a.price} USD/h'))
        out = call('POST', '/pods', body, send=a.yes)
        if out is None:
            print('nothing was created (add --yes to send it)')
            return
        rows = ledger()
        rows.append(dict(id=out.get('id'), name=a.name, gpu=a.gpu, cloud=a.cloud, created_utc=now().isoformat(),
                         deadline_utc=(now() + timedelta(hours=a.hours)).isoformat(), price_per_hour=a.price, terminated_utc=None))
        save(rows)
        print('created', out.get('id'), '| status', out.get('status'), '| run `get` until RUNNING, and `reap` or `terminate` at the end')
    elif a.cmd == 'list':
        out = call('GET', '/pods')
        if out is not None:
            for x in out.get('pods', []):
                print(x.get('id'), x.get('name'), x.get('status'), 'USD/h', x.get('cost'))
            print('ledger:', [(x['id'], x['deadline_utc'][:16], 'terminated' if x['terminated_utc'] else 'open') for x in ledger()])
    elif a.cmd == 'get':
        out = call('GET', f'/pods/{a.pod}')
        if out is not None:
            ssh = (out.get('ssh') or {}).get('direct') or {}
            print('status', out.get('status'), '| USD/h', out.get('cost'), '| ssh (direct, supports scp):', ssh.get('command'))
    elif a.cmd == 'stop':
        out = call('POST', f'/pods/{a.pod}/action', dict(action='stop'))
        if out is not None:
            print('stop requested; status', out.get('status'), '(a stopped pod still pays for its volume)')
    elif a.cmd == 'terminate':
        call('DELETE', f'/pods/{a.pod}', send=a.yes)
        if a.yes and os.environ.get('RUNPOD_API_KEY'):
            rows = ledger()
            for x in rows:
                if x['id'] == a.pod:
                    x['terminated_utc'] = now().isoformat()
            save(rows)
            print('terminated', a.pod)
    elif a.cmd == 'reap':
        rows = ledger()
        due = [x for x in rows if not x['terminated_utc'] and datetime.fromisoformat(x['deadline_utc']) <= now()]
        print('pods past their deadline:', [x['id'] for x in due])
        for x in due:
            call('DELETE', f"/pods/{x['id']}", send=a.yes)
            if a.yes and os.environ.get('RUNPOD_API_KEY'):
                x['terminated_utc'] = now().isoformat()
        if due and a.yes and os.environ.get('RUNPOD_API_KEY'):
            save(rows)


if __name__ == '__main__':
    main()
