"""Curator: verify class-3-like answers with PubChem, select the panel by hash, write blind packets.

Answers, strata and the case map go to a PRIVATE folder outside the project (argv[1]) until the
analysts' predictions are frozen. Only aggregate counts are printed. CPU one thread.
"""
import os
for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[n] = '1'
import sys, json, hashlib, collections
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'tools'))
sys.path.insert(0, str(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload'))
import pubchem as pc  # noqa: E402
from metric_key import metric_key  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog('rdApp.*')
PRIV = Path(sys.argv[1]).resolve()
assert ROOT not in PRIV.parents, 'private folder must be outside the project'
PRIV.mkdir(parents=True, exist_ok=True)
SALT = 'claude-ciego-c3-20261106-k7f2'
R = ROOT / 'experiments'
SIZES = {'C3_OUT': 12, 'C3_IN': 6, 'F_PC': 4, 'F_CTX': 2, 'F_RANK': 3, 'CTRL': 3}


def h(s):
    return hashlib.sha256((SALT + '|' + s).encode()).hexdigest()


a = pd.read_parquet(R / 'r53_catalogue_coverage/per_query.parquet')
b = pd.read_parquet(R / 'r55_pubchem_identity_audit/per_query.parquet')[['molecule_id', 'verified_catalogue', 'known_annotation_inconsistent']]
d = a.merge(b, on='molecule_id')
labels = {x['molecule_id']: x for x in json.loads((R / 'r10_r8_confirmation_0479_gpu/upload/labels.json').read_text(encoding='utf-8'))}
base = pd.read_csv(R / 'r10_r8_confirmation_0479_gpu/output/r10_baseline_0479.csv').set_index('molecule_id').smiles.to_dict()
q = pd.read_parquet(R / 'r10_r8_confirmation_0479_gpu/upload/queries.parquet')

ok = (d.truth_support == 'supported') & (~d.known_annotation_inconsistent)
d = d[ok].copy()
c3cand = d[(~d.verified_catalogue) & (~d.in_catalogue) & (d.raw_coconut_direct_matches == 0) & (d.raw_coconut_rejected_matches == 0)]
print('excluded (unsupported or inconsistent):', int((~ok).sum()), '| class-3 candidates before PubChem check:', len(c3cand))

verif = {}
for mid in c3cand.molecule_id:
    lab = labels[mid]
    m = Chem.MolFromSmiles(lab['smiles'])
    Chem.RemoveStereochemistry(m)
    smi = Chem.MolToSmiles(m)
    ident = pc.identity_cids(smi, 'same_connectivity')
    fcids = pc.formula_cids(lab['formula'])
    keys_hit = 0
    if fcids:
        props = pc.properties(fcids, props='ConnectivitySMILES')
        for p in props:
            s = p.get('ConnectivitySMILES')
            if s and metric_key(s) == lab['key']:
                keys_hit += 1
    verif[mid] = dict(identity_cids=len(ident), formula_cids=len(fcids), formula_key_hits=keys_hit)
    print('checked', len(verif), '/', len(c3cand), flush=True)

c3_verified = [m for m, v in verif.items() if v['identity_cids'] == 0 and v['formula_key_hits'] == 0]
c3_alias = [m for m in verif if m not in c3_verified]
print('class-3-like verified absent from PubChem by both checks:', len(c3_verified), '| found by alias:', len(c3_alias))

d['c3'] = d.molecule_id.isin(c3_verified)
strata = {
    'C3_OUT': d[d.c3 & (d.bottleneck == '06_outside_admitted_catalogue')],
    'C3_IN': d[d.c3 & d.bottleneck.isin(['01_correct_first', '02_rerank_within_25'])],
    'F_PC': d[(~d.c3) & d.verified_catalogue & (d.bottleneck == '06_outside_admitted_catalogue')],
    'F_CTX': d[(~d.c3) & (d.bottleneck == '03_expand_existing_context')],
    'F_RANK': d[(~d.c3) & ~d.molecule_id.isin(c3_alias) & (d.bottleneck == '02_rerank_within_25')],
    'CTRL': d[(~d.c3) & ~d.molecule_id.isin(c3_alias) & (d.bottleneck == '01_correct_first')],
}
chosen = []
for name, df in strata.items():
    ids = sorted(df.molecule_id, key=h)[:SIZES[name]]
    chosen += [(name, m) for m in ids]
    print(f'{name}: available {len(df)}, chosen {len(ids)}')

order = sorted(chosen, key=lambda x: h('case|' + x[1]))
cases, private = [], {}
pk = HERE / 'packets'
pk.mkdir(exist_ok=True)
for i, (stratum, mid) in enumerate(order, 1):
    cid = f'K{i:02d}'
    rows = q[q.molecule_id == mid]
    spectra = []
    for j, r in enumerate(rows.itertuples(), 1):
        mz = np.asarray(r.ms2_mzs, float)
        it = np.asarray(r.ms2_normalized_intensities, float)
        o = np.argsort(mz)
        ce = r.collision_energy_ev
        spectra.append(dict(view=j, adduct=r.adduct, ionization_mode=r.ionization_mode, instrument_type=r.instrument_type,
                            precursor_mz=float(r.precursor_mz),
                            collision_energy_ev=(list(map(float, ce)) if ce is not None and len(ce) else None),
                            base_peak_intensity=(float(r.base_peak_intensity) if r.base_peak_intensity == r.base_peak_intensity else None),
                            peaks=[[round(float(mz[k]), 5), round(float(it[k]), 5)] for k in o]))
    packet = dict(case_id=cid, n_spectra=len(spectra), spectra=spectra,
                  note='Panel externo. Solo espectros y metadatos. La estructura podria no estar en bases de datos publicas.')
    (pk / f'{cid}.json').write_text(json.dumps(packet, indent=1), encoding='utf-8')
    lab = labels[mid]
    brank = int(d.loc[d.molecule_id == mid, 'baseline_rank'].iloc[0])
    private[cid] = dict(molecule_id=mid, stratum=stratum, smiles=lab['smiles'], key=lab['key'], formula=lab['formula'],
                        mass=lab['mass'], scaffold=lab.get('scaffold'), base_rank=brank,
                        base_top25=str(base.get(mid, '')).split(';'), pubchem_check=verif.get(mid))
    cases.append(cid)

(PRIV / 'ANSWERS_PRIVATE.json').write_text(json.dumps(dict(salt=SALT, cases=private), indent=1), encoding='utf-8')
man = dict(created_by='curate.py (Claude Opus 5.5)', n_cases=len(cases), case_ids=cases,
           strata_sizes=collections.Counter(s for s, _ in order), salt_sha256=hashlib.sha256(SALT.encode()).hexdigest(),
           pubchem_class3_check=dict(candidates=len(c3cand), verified_absent=len(c3_verified), alias_found=len(c3_alias)),
           packets_sha256={c: hashlib.sha256((pk / f'{c}.json').read_bytes()).hexdigest() for c in cases},
           private_answers_sha256=hashlib.sha256((PRIV / 'ANSWERS_PRIVATE.json').read_bytes()).hexdigest(),
           note='Mapa caso->estrato y respuestas fuera del proyecto hasta congelar las predicciones.')
(HERE / 'PANEL_MANIFEST.json').write_text(json.dumps(man, indent=1), encoding='utf-8')
print('cases written:', len(cases), dict(man['strata_sizes']))
