"""Run the blind mass and fragment census for natural acyl replacements."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from chemistry import clean, join, parsed_piece, smoke, split


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key


CATALOGUE = ROOT / 'research_wide/catalogue_inputs/natural_products.parquet'
PANELS = {key: ROOT / path for key, path in {
    'rypar':'exp03/panel', 'ciead':'exp03/panel/ciead', 'myco':'exp07/myco_panel', 'mfsa':'exp29'}.items()}
PROTON = 1.007276466621
ELECTRON = 0.000548579909
WATER = 18.010564684
OH = 17.002739652
OFFSETS = {'[M+H]+':PROTON, '[M-H]-':-PROTON, '[M+Na]+':22.989220702,
           '[M+NH4]+':18.033825553, '[M+K]+':38.963157907}
MAX_PAIRS = 5000


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def inventory():
    library = pq.read_table(CATALOGUE, columns=['smiles','scorer_key','n_heavy']).to_pylist()
    known_keys = {r['scorer_key'] for r in library if r['scorer_key']}
    cores, sides = defaultdict(dict), defaultdict(dict)
    observed = defaultdict(set)
    support = defaultdict(set)
    for row in library:
        if not row['scorer_key'] or not 8 <= row['n_heavy'] <= 80:
            continue
        mol = clean(row['smiles'])
        if mol is None:
            continue
        for domain, core, acyl, core_mass, acyl_mass in split(mol):
            cores[domain][core] = core_mass
            sides[domain][acyl] = acyl_mass
            observed[domain, core].add(acyl)
            support[domain, acyl].add(row['scorer_key'])
    packed = {}
    for domain in sorted(cores):
        c = sorted((mass, core) for core, mass in cores[domain].items())
        a = sorted((mass, acyl) for acyl, mass in sides[domain].items() if len(support[domain, acyl]) >= 2)
        packed[domain] = (c, a, np.array([mass for mass, _ in c]), np.array([mass for mass, _ in a]))
    counts = {domain: dict(cores=len(c), observed_acyl=len(sides[domain]), eligible_acyl=len(a),
                           observed_pairs=sum(len(values) for (d, _), values in observed.items() if d == domain))
              for domain, (c, a, _, _) in packed.items()}
    return packed, observed, {k:len(v) for k,v in support.items()}, known_keys, counts


def composition(mol):
    elements = Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum())
    elements[1] += sum(a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetAtomicNum())
    return sorted((number, count) for number, count in elements.items() if count)


def encode_parts(packed,support):
    cores, acyls = [], []
    core_ids, acyl_ids = {}, {}
    for domain, (c,a,*_) in packed.items():
        for mass, piece in c:
            core_ids[domain,piece] = len(cores)
            cores.append(dict(smiles=piece,mass=mass,composition=composition(parsed_piece(piece)),domain=domain))
        for mass, piece in a:
            acyl_ids[domain,piece] = len(acyls)
            acyls.append(dict(smiles=piece,mass=mass,composition=composition(parsed_piece(piece)),domain=domain,
                              supports=support[domain,piece]))
    return dict(cores=cores,acyls=acyls),core_ids,acyl_ids


@dataclass(frozen=True)
class Scan:
    id: str
    adduct: str
    precursor: float
    mz: tuple
    intensity: tuple


def queries(path):
    groups = defaultdict(list)
    columns = ['molecule_id','spectrum_id','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    input_rows = pq.read_table(path, columns=columns).to_pylist()
    for row in input_rows:
        mid = row['molecule_id']
        groups[mid]
        precursor = row['precursor_mz']
        if row['adduct'] not in OFFSETS or not precursor or not np.isfinite(precursor) or precursor <= 0:
            continue
        m = np.asarray(row['ms2_mzs'])
        v = np.asarray(row['ms2_normalized_intensities'])
        valid = np.isfinite(m) & np.isfinite(v) & (m >= 45) & (m < precursor - .05) & (v > 0)
        m, v = m[valid], v[valid]
        if len(v):
            v = v / v.max()
        hits = sorted((float(mz),float(i)) for mz,i in zip(m,v,strict=True) if i >= .01)
        groups[mid].append(Scan(row['spectrum_id'],row['adduct'],precursor,
                                tuple(x[0] for x in hits),tuple(x[1] for x in hits)))
    return dict(groups)


def donor_map(groups):
    by_adduct = defaultdict(list)
    for mid, scans in groups.items():
        for row in scans:
            if row.adduct in ('[M+H]+','[M-H]-'):
                by_adduct[row.adduct].append((mid,row))
    result = {}
    for entries in by_adduct.values():
        for mid, row in entries:
            options = [(abs(other.precursor-row.precursor), other.id, other) for donor, other in entries if donor != mid]
            if options:
                distance, _, other = min(options)
                if distance <= 20:
                    result[row.id] = other
    return result


def candidate_pairs(masses, packed, observed):
    pairs = {}
    for domain, (cores, acyls, cm, am) in packed.items():
        for mass in masses:
            delta = mass * 1e-5
            low = np.searchsorted(am, mass - cm - delta)
            high = np.searchsorted(am, mass - cm + delta, side='right')
            for i in np.flatnonzero(high > low):
                core_mass, core = cores[i]
                for j in range(low[i],high[i]):
                    acyl_mass, acyl = acyls[j]
                    if acyl not in observed[domain,core]:
                        pairs[domain,core,acyl] = (core_mass,acyl_mass)
                    if len(pairs) > MAX_PAIRS:
                        return None
    return pairs


def hits(spectrum, targets):
    positions = set()
    for target in targets:
        left = bisect_left(spectrum.mz,target - .01)
        right = bisect_right(spectrum.mz,target + .01)
        positions.update(range(left,right))
    return positions


def evidence(measurement, acyl_mass):
    acid = acyl_mass + OH
    if measurement.adduct == '[M+H]+':
        acyl_targets = (acyl_mass - ELECTRON, acid + PROTON)
    elif measurement.adduct == '[M-H]-':
        acyl_targets = (acid - PROTON,)
    else:
        return 0.
    left = hits(measurement, acyl_targets)
    right = hits(measurement, (measurement.precursor-acid, measurement.precursor-(acid-WATER)))
    return max((sqrt(measurement.intensity[i] * measurement.intensity[j])
                for i in left for j in right if i != j),default=0.)


@lru_cache(maxsize=100000)
def product(core, acyl):
    try:
        mol = join(core,acyl)
    except (RuntimeError, ValueError):
        return None
    smiles = Chem.MolToSmiles(mol)
    key = metric_key(smiles)
    return (key,smiles,Descriptors.ExactMolWt(mol)) if key else None


def run_query(scans, donors, packed, observed, core_ids, acyl_ids):
    masses = sorted({s.precursor-OFFSETS[s.adduct] for s in scans})
    pairs = candidate_pairs(masses,packed,observed)
    counts = Counter(eligible_views=len(scans), donor_views=sum(s.id in donors for s in scans))
    if pairs is None:
        return dict(counts, mass_pairs_lower_bound=MAX_PAIRS + 1, truncated=True),[]
    counts['mass_pairs'] = len(pairs)
    paths, cache = [], {}
    for (domain,core,acyl), (core_mass,acyl_mass) in pairs.items():
        mass = core_mass+acyl_mass
        compatible = [s for s in scans if abs(mass - (s.precursor-OFFSETS[s.adduct])) <= mass*1e-5]
        if not compatible:
            continue
        evidence_key = acyl,tuple(s.id for s in compatible)
        if evidence_key not in cache:
            real = max(evidence(s,acyl_mass) for s in compatible)
            decoy = max((evidence(donors[s.id],acyl_mass) for s in compatible if s.id in donors),default=0.)
            cache[evidence_key] = real,decoy
        real,decoy = cache[evidence_key]
        paths.append([core_ids[domain,core],acyl_ids[domain,acyl],round(real,8),round(decoy,8)])
    counts['spectral_paths'] = sum(row[2] > 0 for row in paths)
    counts['donor_paths'] = sum(row[3] > 0 for row in paths)
    return dict(counts,truncated=False),sorted(paths)


def main():
    RDLogger.DisableLog('rdApp.*')
    smoke()
    packed,observed,support,known,counts = inventory()
    print('Source',len(known),counts,flush=True)
    parts,core_ids,acyl_ids = encode_parts(packed,support)
    parts_path = HERE/'parts.json'
    parts_path.write_text(json.dumps(parts,separators=(',',':'))+'\n',encoding='utf-8')
    panels = {}
    for name, folder in PANELS.items():
        blind = folder / 'blind/casmi_blind_panel.parquet'
        source = digest(blind)
        assert source == json.loads((folder/'blind/blind_manifest.json').read_bytes())['sha256']
        groups = queries(blind)
        donors = donor_map(groups)
        total = Counter()
        out = HERE / f'{name}_blind.jsonl'
        pending = out.with_suffix('.tmp')
        with pending.open('w',encoding='utf-8') as handle:
            for mid,scans in sorted(groups.items()):
                diagnostic,paths = run_query(scans,donors,packed,observed,core_ids,acyl_ids)
                total.update(queries=1,covered_mass=bool(paths),covered_spectral=bool(diagnostic.get('spectral_paths')),
                             covered_donor=bool(diagnostic.get('donor_paths')),truncated=diagnostic['truncated'],
                             paths=len(paths),pairs=diagnostic.get('mass_pairs',0))
                handle.write(json.dumps(dict(molecule_id=mid,diagnostic=diagnostic,paths=paths),
                                        sort_keys=True,separators=(',',':'))+'\n')
        pending.replace(out)
        panels[name] = dict(total,blind_sha=source,proposals_sha=digest(out))
        print(name,panels[name],flush=True)
    frozen = dict(panels=panels,source_sha=digest(CATALOGUE),source_key_count=len(known),domains=counts,parts_sha=digest(parts_path),
                  protocol=digest(HERE/'PROTOCOL.md'),generator=digest(Path(__file__)),chemistry=digest(HERE/'chemistry.py'))
    (HERE/'freeze.json').write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
