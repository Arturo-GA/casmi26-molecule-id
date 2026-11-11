"""Polite PubChem PUG REST / E-utilities client with on-disk cache (small JSON files).

Functions return plain Python objects. No identity search by name; structure/formula/mass queries only.
Rate: one request at a time per process with >=0.3 s spacing, retries with backoff on 429/503/timeouts.
"""
import json, time, hashlib, urllib.parse, urllib.request, urllib.error
from pathlib import Path

BASE = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug'
EUTILS = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi'
CACHE = Path(__file__).resolve().parent / 'cache_pubchem'
CACHE.mkdir(exist_ok=True)
PROPS = 'SMILES,ConnectivitySMILES,MolecularFormula,MonoisotopicMass,PatentCount,LiteratureCount,Title'
_last = [0.0]
UA = {'User-Agent': 'casmi-blind-study/1.0 (research script)'}
LOCK = CACHE / '_global.lock'
STAMP = CACHE / '_global_last_request.txt'
SPACING = 0.28  # seconds between request starts across ALL processes (< 4 per second)


def _global_slot():
    """Cross-process spacing of request starts using an exclusive lock file (stale after 15 s)."""
    import os
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > 15:
                    LOCK.unlink()
            except Exception:
                pass
            time.sleep(0.05)
            if time.time() - t0 > 120:
                return
    try:
        try:
            last = float(STAMP.read_text())
        except Exception:
            last = 0.0
        wait = SPACING - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        STAMP.write_text(repr(time.time()))
    finally:
        os.close(fd)
        try:
            LOCK.unlink()
        except Exception:
            pass


def _get(url, data=None, timeout=90, tries=6):
    key = hashlib.sha256((url + '|' + (data or '')).encode()).hexdigest()[:32]
    cp = CACHE / f'{key}.json'
    if cp.exists():
        return json.loads(cp.read_text(encoding='utf-8'))
    err = None
    for k in range(tries):
        _global_slot()
        try:
            req = urllib.request.Request(url, data=data.encode() if data else None, headers=UA)
            if data:
                req.add_header('Content-Type', 'application/x-www-form-urlencoded')
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode('utf-8')
            _last[0] = time.time()
            obj = json.loads(body)
            cp.write_text(json.dumps(obj), encoding='utf-8')
            return obj
        except urllib.error.HTTPError as e:
            _last[0] = time.time()
            if e.code == 404:
                obj = {'_not_found': True}
                cp.write_text(json.dumps(obj), encoding='utf-8')
                return obj
            err = f'HTTP {e.code}'
            if e.code in (400,):
                try:
                    msg = e.read().decode('utf-8')[:300]
                except Exception:
                    msg = ''
                return {'_error': err, 'message': msg}
            time.sleep(min(60, 2 ** k * 2))
        except Exception as e:  # timeouts, connection resets
            _last[0] = time.time()
            err = repr(e)[:200]
            time.sleep(min(60, 2 ** k * 2))
    return {'_error': err or 'failed'}


def formula_cids(formula, allow_other_elements=False):
    q = f'{BASE}/compound/fastformula/{urllib.parse.quote(formula)}/cids/JSON'
    if allow_other_elements:
        q += '?AllowOtherElements=true'
    d = _get(q, timeout=180)
    return d.get('IdentifierList', {}).get('CID', [])


def identity_cids(smiles, identity_type='same_connectivity'):
    q = f'{BASE}/compound/fastidentity/smiles/cids/JSON?identity_type={identity_type}'
    d = _get(q, data='smiles=' + urllib.parse.quote(smiles))
    return d.get('IdentifierList', {}).get('CID', [])


def similarity_cids(smiles, threshold=90, max_records=2000):
    q = f'{BASE}/compound/fastsimilarity_2d/smiles/cids/JSON?Threshold={int(threshold)}&MaxRecords={int(max_records)}'
    d = _get(q, data='smiles=' + urllib.parse.quote(smiles), timeout=180)
    return d.get('IdentifierList', {}).get('CID', [])


def substructure_cids(smiles_or_smarts, max_records=10000, smarts=False):
    kind = 'smarts' if smarts else 'smiles'
    q = f'{BASE}/compound/fastsubstructure/{kind}/cids/JSON?MaxRecords={int(max_records)}'
    d = _get(q, data=f'{kind}=' + urllib.parse.quote(smiles_or_smarts), timeout=240)
    return d.get('IdentifierList', {}).get('CID', [])


def mass_range_cids(lo, hi, retmax=100000):
    """E-utilities search on monoisotopic mass range [lo, hi] (Da). Returns CIDs (may be many)."""
    out, start = [], 0
    while True:
        params = dict(db='pccompound', term=f'{lo:.5f}:{hi:.5f}[MonoisotopicMass]', retmode='json',
                      retmax=min(10000, retmax - len(out)), retstart=start)
        d = _get(EUTILS + '?' + urllib.parse.urlencode(params), timeout=120)
        r = d.get('esearchresult', {})
        ids = [int(x) for x in r.get('idlist', [])]
        out += ids
        total = int(r.get('count', 0) or 0)
        start += len(ids)
        if not ids or start >= total or len(out) >= retmax:
            return out, total


def properties(cids, props=PROPS, chunk=400):
    rows = []
    cids = [int(c) for c in cids]
    for i in range(0, len(cids), chunk):
        part = cids[i:i + chunk]
        d = _get(f'{BASE}/compound/cid/property/{props}/JSON', data='cid=' + ','.join(map(str, part)), timeout=180)
        rows += d.get('PropertyTable', {}).get('Properties', [])
    return rows
