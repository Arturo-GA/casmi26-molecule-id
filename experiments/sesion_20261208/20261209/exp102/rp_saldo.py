"""EXP102: RunPod account state, read-only. Prints no credential, ever.

Reads the API key from %USERPROFILE%\\.runpod\\config.toml and asks only for the balance, the current
burn rate and the pods already running, so the spend can be stated before anything is launched.
"""
import json
import os
import re
import sys
import urllib.request

CFG = os.path.join(os.path.expanduser('~'), '.runpod', 'config.toml')
URL = 'https://api.runpod.io/graphql'

Q = """query { myself {
  clientBalance currentSpendPerHr
  pods { id name desiredStatus costPerHr machine { gpuDisplayName } }
} }"""


def key():
    txt = open(CFG, encoding='utf-8').read()
    for m in re.finditer(r"""^\s*api_?key\s*=\s*['"]([^'"]+)['"]""", txt, re.M):
        if m.group(1).strip():
            return m.group(1).strip()
    raise SystemExit('no hay api key utilizable en el config de RunPod')


def diagnose():
    """Say WHICH entry is being read and WHETHER the modern REST endpoint accepts it.

    Prints no part of the key: only its length and whether it has the 'rpa_' prefix that RunPod's
    current API keys carry, which is enough to tell a stale key from a misplaced one.
    """
    txt = open(CFG, encoding='utf-8').read()
    print(f'archivo: {CFG}')
    sec = 'raiz'
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith('['):
            sec = s
        m = re.match(r"""^\s*(api_?key)\s*=\s*['"]([^'"]*)['"]""", line)
        if m:
            v = m.group(2).strip()
            print(f'  seccion {sec:10s} clave «{m.group(1)}»: '
                  + (f'{len(v)} caracteres, prefijo rpa_ {"si" if v.startswith("rpa_") else "no"}'
                     if v else 'VACIA'))
    k = key()
    print(f'  -> el cliente usa la primera no vacia: {len(k)} caracteres')
    for url, hdr in (('https://rest.runpod.io/v1/pods', {'Authorization': 'Bearer ' + k}),
                     ('https://api.runpod.io/graphql', {'Content-Type': 'application/json',
                                                        'Authorization': 'Bearer ' + k}),
                     (URL + '?api_key=' + k, {'Content-Type': 'application/json'})):
        try:
            req = urllib.request.Request(
                url, headers=hdr,
                data=None if 'rest.' in url else json.dumps({'query': '{myself{clientBalance}}'}).encode())
            with urllib.request.urlopen(req, timeout=45) as r:
                print(f'  {url.split("?")[0]} -> HTTP {r.status} OK')
        except Exception as e:
            print(f'  {url.split("?")[0]} -> {type(e).__name__} {getattr(e, "code", "")}')


def main():
    diagnose()
    # RunPod's GraphQL takes the key as a query parameter, not as a Bearer header (that gives 401)
    req = urllib.request.Request(
        URL + '?api_key=' + key(), data=json.dumps({'query': Q}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read())
    if d.get('errors'):
        print('la API respondio con error:', str(d['errors'])[:300])
        return 1
    me = d['data']['myself']
    print(f'saldo: {me.get("clientBalance")} USD | gasto actual por hora: '
          f'{me.get("currentSpendPerHr")} USD/h')
    pods = me.get('pods') or []
    print(f'pods existentes: {len(pods)}')
    for p in pods:
        print(f'   {p["id"]} {p.get("name")} {p.get("desiredStatus")} '
              f'{p.get("costPerHr")} USD/h {(p.get("machine") or {}).get("gpuDisplayName")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
