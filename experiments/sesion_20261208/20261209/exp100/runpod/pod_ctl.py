"""Runpod control for gate C0 of line C (glacier_tims_c0_20261207: GLACIER fine-tuned on enveda-180 timsTOF spectra).

Copy of experiments/fp_sim_teacher_b0_20261207/runpod/pod_ctl.py (line B, same controller lineage). C0 changes only
the constants and labels: own pod name, receipt and ssh identity folder; GPUs RTX 4090, L40S, A40, RTX A6000 (MAGMa
is CPU-bound: the 4090 comes with the most vCPU); rate cap 1.10 USD/h; all-in budget 15 USD; 16 h lifetime; 80 GB
disk; driver for CUDA 12.8 (the image). One change in launch(): the pod's own self-delete timer is set per GPU to
min(16 h, budget / listed rate - 10 min), so the budget holds even if the local guard stops (16 h x 1.09 USD/h on
an L40S would pass 15 USD). Nothing else changed.

Modeled on Arturo's e101a_runpod scripts (pod.ps1 / connect.ps1): one pod with a fixed name, a local receipt
(pod.json, no secrets), a self-delete timer inside the pod that uses the pod-scoped credential Runpod injects, and a
local guard that deletes the pod when the rate, budget or time cap is passed.

The Runpod key is decrypted from the user's DPAPI file and kept in this process's memory only: it is never printed,
written to a file or a log, passed to a subprocess or sent to the pod.

  python pod_ctl.py rates            public secure prices of the candidate GPUs (no key)
  python pod_ctl.py launch           create the pod (refuses if a pod with the name or a receipt already exists)
  python pod_ctl.py status           refresh the receipt
  python pod_ctl.py guard            loop: delete the pod past the caps; exits when the pod is gone
  python pod_ctl.py finish           delete the pod and confirm through the API that it no longer exists
  python pod_ctl.py sshcmd           print the ssh command prefix for this pod (identity, port, host; no secrets)
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

# EXP100: replay of the 0.531 stack + cosmorin Iter17 + our layers on the 607 panel, inside the exact Kaggle GPU image
# (the same digest the competition notebooks run on). The image has no sshd/runpodctl: the boot command installs
# openssh-server and the self-delete timer calls the REST API with the pod-scoped key Runpod injects in the pod.
NAME = os.environ.get('POD_NAME', 'casmi26-exp100-replay0532-20261211')
HERE = Path(__file__).resolve().parent
RECEIPT = HERE / (os.environ['POD_RECEIPT'] if os.environ.get('POD_RECEIPT') else 'pod.json')
WIRE = Path(os.environ['LOCALAPPDATA']) / 'casmi26-exp91-wire'
IDENTITY = WIRE / 'exp91_ed25519'
KNOWN = WIRE / 'known_hosts_exp100'
KEYFILE = Path(os.environ['LOCALAPPDATA']) / 'gemma-runpod-key.dpapi'
ENDPOINT = 'https://api.runpod.io/v2/pods'
GRAPHQL = 'https://api.runpod.io/graphql'
GPUS = ['NVIDIA GeForce RTX 4090', 'NVIDIA RTX A6000', 'NVIDIA L40S', 'NVIDIA A40']
RATE_CAP = 1.10           # USD per compute hour
BUDGET = float(os.environ.get('POD_BUDGET', '18.70'))     # USD for this pod (11-dic: 20 cap - 13.5 spent)
LIFETIME_S = int(os.environ.get('POD_LIFETIME_S', 16 * 3600))  # pod deletes itself this long after creation
IMAGE = 'gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
DISK_GB = 220
MIN_CUDA = os.environ.get('GPUCHECK_MIN_CUDA', '13.0')   # torch 2.11+cu130 in the Kaggle image


import base64 as _b64
B64BOOT = _b64.b64encode((HERE / 'boot.sh').read_bytes().replace(b'\r\n', b'\n')).decode('ascii')


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _runpod_key() -> str:
    """EXP91: the key lives in runpodctl's own config (~/.runpod/config.toml); read in memory only, never printed."""
    import tomllib
    cfg = tomllib.loads((Path.home() / '.runpod' / 'config.toml').read_text(encoding='utf-8'))
    k = cfg.get('apikey') or (cfg.get('default') or {}).get('api_key')
    if not k:
        raise OSError('no Runpod key in config.toml')
    return k


def _runpod_key_dpapi() -> str:
    class Blob(ctypes.Structure):
        _fields_ = [('cbData', wintypes.DWORD), ('pbData', ctypes.POINTER(ctypes.c_ubyte))]
    raw = bytes.fromhex(KEYFILE.read_text(encoding='ascii').strip())
    buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    src, out = Blob(len(raw), buf), Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(src), None, None, None, None, 0, ctypes.byref(out)):
        raise OSError('DPAPI could not decrypt the Runpod key file')
    try:
        return ctypes.string_at(out.pbData, out.cbData).decode('utf-16-le')
    finally:
        ctypes.windll.kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        ctypes.windll.kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


def _scrub(text: str) -> str:
    text = re.sub(r'ssh-ed25519\s+[A-Za-z0-9+/=]+(\s+\S+)?', 'public-key', str(text))
    return re.sub(r'(?i)bearer\s+\S+', 'bearer <hidden>', text)


class Api:
    def __init__(self):
        self._h = {'Authorization': 'Bearer ' + _runpod_key(), 'Content-Type': 'application/json',
                   'Accept': 'application/json', 'User-Agent': 'c0ctl/1.0'}

    def call(self, method, url, body=None, timeout=30):
        data = None if body is None else json.dumps(body).encode('utf-8')
        req = urllib.request.Request(url, data=data, method=method, headers=self._h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode('utf-8', 'replace')
                return r.status, (json.loads(txt) if txt.strip() else None)
        except urllib.error.HTTPError as e:
            txt = e.read().decode('utf-8', 'replace')
            try:
                return e.code, json.loads(txt)
            except Exception:
                return e.code, {'raw': _scrub(txt)[:400]}

    def close(self):
        self._h.clear()


def public_rates():
    body = json.dumps({'query': '{ gpuTypes { id securePrice } }'}).encode()
    req = urllib.request.Request(GRAPHQL, data=body, method='POST',
                                 headers={'Content-Type': 'application/json', 'User-Agent': 'c0ctl/1.0'})
    with urllib.request.urlopen(req, timeout=15) as r:
        d = json.loads(r.read())
    return {g['id']: float(g['securePrice']) for g in d['data']['gpuTypes'] if g.get('securePrice') is not None}


def _unwrap(j):
    return j.get('pod', j) if isinstance(j, dict) else j


def own_pod(api):
    st, j = api.call('GET', ENDPOINT, timeout=20)
    if st != 200:
        raise RuntimeError(f'listing pods failed: http {st} {_scrub(json.dumps(j))[:300]}')
    pods = j.get('pods', []) if isinstance(j, dict) else (j or [])
    mine = [p for p in pods if p.get('name') == NAME]
    if len(mine) > 1:
        raise RuntimeError('duplicate experiment pod names; refusing to pick one')
    if not mine:
        return None
    st, p = api.call('GET', f"{ENDPOINT}/{mine[0]['id']}", timeout=20)
    if st == 404:
        return None
    if st != 200:
        raise RuntimeError(f'reading the pod failed: http {st}')
    return _unwrap(p)


def load_receipt():
    return json.loads(RECEIPT.read_text(encoding='utf-8')) if RECEIPT.exists() else {}


def save_receipt(pod=None, **kw):
    st = load_receipt()
    if pod is not None:
        ssh = pod.get('ssh') if isinstance(pod.get('ssh'), dict) else {}
        direct = ssh.get('direct') if isinstance(ssh.get('direct'), dict) else None
        st.update(id=pod.get('id', st.get('id')), name=pod.get('name', st.get('name')),
                  created=pod.get('createdAt', st.get('created')), usd_per_compute_hour=pod.get('cost', st.get('usd_per_compute_hour')),
                  gpu=(pod.get('gpu') or {}).get('id', st.get('gpu')), image=pod.get('image', st.get('image')),
                  disk_gb=pod.get('disk', st.get('disk_gb')), status=pod.get('status', st.get('status')),
                  ssh=direct or st.get('ssh'))
    st.update(usd_hourly_cap=RATE_CAP, all_in_budget_usd=BUDGET, **kw)
    tmp = RECEIPT.with_name(RECEIPT.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(st, indent=1), encoding='utf-8')
    os.replace(tmp, RECEIPT)
    ssh = st.get('ssh') or {}
    print(f"pod={st.get('id')} status={st.get('status')} gpu={st.get('gpu')} usd_per_h={st.get('usd_per_compute_hour')} "
          f"ssh_ready={bool(ssh.get('host'))} ended={st.get('ended_utc', '')}", flush=True)
    return st


def finish(api, pod):
    rec = load_receipt()
    if pod.get('name') != NAME or not re.fullmatch(r'[A-Za-z0-9_-]+', str(pod.get('id', ''))):
        raise RuntimeError('unexpected pod identity')
    if rec.get('id') != pod['id']:
        raise RuntimeError('receipt does not match the experiment pod')
    st, j = api.call('DELETE', f"{ENDPOINT}/{pod['id']}", timeout=30)
    if st not in (200, 202, 204, 404):
        raise RuntimeError(f'delete failed: http {st} {_scrub(json.dumps(j))[:300]}')
    save_receipt(pod, status='TERMINATION_ACCEPTED', ended_utc=now_iso())
    for _ in range(24):                      # confirm through the API that the pod is gone
        time.sleep(5)
        if own_pod(api) is None:
            st2, _ = api.call('GET', f"{ENDPOINT}/{pod['id']}", timeout=20)
            save_receipt(None, status='DELETED_CONFIRMED', deletion_confirmed_utc=now_iso(),
                         confirm_http_by_id=st2)
            return True
    save_receipt(None, status='TERMINATION_ACCEPTED_UNCONFIRMED')
    return False


def cost_so_far(rec, pod=None):
    rate = float((pod or {}).get('cost') or rec.get('usd_per_compute_hour') or 0)
    created = datetime.fromisoformat(str(rec['created']).replace('Z', '+00:00'))
    hours = (datetime.now(timezone.utc) - created).total_seconds() / 3600
    return rate, hours, rate * hours


def launch(api):
    if RECEIPT.exists():
        raise SystemExit('a receipt already exists; check it before creating another pod')
    if own_pod(api) is not None:
        raise SystemExit('a pod with the experiment name already exists')
    WIRE.mkdir(parents=True, exist_ok=True)
    if not IDENTITY.exists():
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', 'casmi26-c0', '-f', str(IDENTITY)],
                       check=True)
    pub = Path(str(IDENTITY) + '.pub').read_text(encoding='ascii').strip()
    if not re.match(r'^ssh-ed25519 [A-Za-z0-9+/=]+ ', pub):
        raise SystemExit('invalid ssh identity')
    try:
        rates = public_rates()
    except Exception as e:
        print('public price listing unavailable:', type(e).__name__, flush=True)
        rates = {}
    for gpu in GPUS:
        if rates.get(gpu, 0.0) > RATE_CAP:
            print(f'skip {gpu}: listed {rates[gpu]} > cap {RATE_CAP}', flush=True)
            continue
        # C0: the pod's own timer keeps the budget even without the local guard: lifetime <= budget / rate - 10 min
        life = max(60, min(LIFETIME_S, int(BUDGET / (rates.get(gpu) or RATE_CAP) * 3600) - 600))
        deadline = int(time.time()) + life
        boot = (f'(left=$(({deadline} - $(date +%s))); if [ "$left" -gt {life} ]; then left={life}; fi; '
                f'if [ "$left" -gt 0 ]; then sleep "$left"; fi; while true; do '
                # 11-dic: rest.runpod.io does not resolve and the stop path refused our key; the timer now DELETEs through the
                # endpoint finish() uses. MUST be tested on a fresh pod (short timer) before any long run.
                f'curl -s -X DELETE "{ENDPOINT}/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"; '
                f'sleep 60; done) >/tmp/time-limit.log 2>&1 & '
                f'echo {B64BOOT} | base64 -d > /tmp/boot.sh; exec bash /tmp/boot.sh')
        body = dict(name=NAME, gpu=dict(id=gpu, count=1, minCudaVersion=MIN_CUDA, minRamPerGpu=16), cloud='SECURE',
                    image=IMAGE, disk=DISK_GB, ports=['22/tcp', '8000/http'], env=dict(PUBLIC_KEY=pub), startSsh=True,
                    startJupyter=False, entrypoint=['/bin/bash', '-c'], cmd=[boot])
        st, j = api.call('POST', ENDPOINT, body, timeout=60)
        if st in (200, 201):
            pod = _unwrap(j) or {}
            if not pod.get('id'):
                pod = own_pod(api) or {}
            rec = save_receipt(pod, requested_shutdown_utc=datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                               deadline_epoch=deadline, min_cuda=MIN_CUDA, listed_rate=rates.get(gpu))
            if not pod.get('cost') or float(pod['cost']) > RATE_CAP:
                print('accepted rate missing or above the cap: deleting', flush=True)
                finish(api, pod)
                RECEIPT.rename(HERE / f"out-of-rate-{pod.get('id')}.json")
                continue
            return rec
        print(f'provision {gpu}: http {st} {_scrub(json.dumps(j))[:350]}', flush=True)
        if st not in (400, 409, 500, 503):
            raise SystemExit('Runpod rejected the provisioning request')
    raise SystemExit('no compatible in-budget secure GPU available now')


def guard(api):
    while True:
        rec = load_receipt()
        if not rec or rec.get('ended_utc'):
            return
        try:
            pod = own_pod(api)
            if pod is None:
                save_receipt(None, status='GONE_SEEN_BY_GUARD', ended_utc=now_iso())
                return
            rate, hours, usd = cost_so_far(rec, pod)
            hard_end = min(int(rec['deadline_epoch']), int(datetime.fromisoformat(
                str(rec['created']).replace('Z', '+00:00')).timestamp()) + LIFETIME_S - 300)
            if rate > RATE_CAP or usd > BUDGET or time.time() >= hard_end:
                print(f'guard: cap reached (rate {rate}, ${usd:.2f}, {hours:.2f} h): deleting', flush=True)
                finish(api, pod)
                return
        except Exception as e:
            print('guard: API error, retrying:', type(e).__name__, _scrub(str(e))[:200], flush=True)
        time.sleep(20)


def sshcmd():
    rec = load_receipt()
    s = rec.get('ssh') or {}
    if rec.get('ended_utc') or not s.get('host') or int(s.get('port') or 0) <= 0:
        raise SystemExit('the pod has no direct ssh endpoint (yet) or has ended')
    w = lambda p: str(p).replace('\\', '/')
    args = ['ssh', '-i', w(IDENTITY), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ForwardAgent=no',
            '-o', 'StrictHostKeyChecking=accept-new', '-o', f'UserKnownHostsFile={w(KNOWN)}', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=6', '-p', str(int(s['port'])),
            f"{s.get('username') or 'root'}@{s['host']}"]
    print(shlex.join(args))


def main():
    act = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if act == 'rates':
        r = public_rates()
        for g in GPUS:
            print(f'{g}: {r.get(g)}')
        return
    if act == 'sshcmd':
        return sshcmd()
    api = Api()
    try:
        if act == 'launch':
            launch(api)
        elif act == 'status':
            pod = own_pod(api)
            if pod is None:
                print('no experiment pod')
            elif load_receipt().get('id') == pod.get('id'):
                rec = save_receipt(pod)
                rate, hours, usd = cost_so_far(rec, pod)
                print(f'elapsed {hours:.2f} h, ~${usd:.2f} at ${rate}/h', flush=True)
            else:
                print('a pod with the experiment name exists but the receipt does not match it', flush=True)
        elif act == 'guard':
            guard(api)
        elif act == 'finish':
            pod = own_pod(api)
            if pod is None:
                print('no experiment pod')
            else:
                ok = finish(api, pod)
                print('deletion confirmed' if ok else 'deletion NOT confirmed yet', flush=True)
        else:
            raise SystemExit(f'unknown action {act}')
    finally:
        api.close()


if __name__ == '__main__':
    main()

