"""A2(a), lectura EXPLORATORIA posterior (no estaba en el protocolo): por que 16 respuestas NP estan en una biblioteca
externa pero la capa ExtLib de la base 0,509 no las alcanza, y calidad del campo exact_mass del MassBank armonizado
(fuente B), con el que la base fabrica el precursor sintetico. Solo lectura; salida en exploratorio/."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

RUN = HERE / 'runs' / '20261124T221306Z_oculto_np'
OUT = HERE / 'exploratorio'
OUT.mkdir(exist_ok=True)
MB = C.ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
EXT = C.ROOT / 'research/external/extlib_gnps_full/ext_meta.parquet'


def cosine(qm, qi, rm, ri, tol=0.015):
    """cell_29 calc_cosine: sqrt intensities, L2, pairs within 0.015 Da, greedy one-to-one by product."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa, ra = qa / (np.linalg.norm(qa) + 1e-12), ra / (np.linalg.norm(ra) + 1e-12)
    j0, j1 = np.searchsorted(rm, qm - tol, 'left'), np.searchsorted(rm, qm + tol, 'right')
    pairs = sorted(((qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])), reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


def main():
    mol = pd.read_csv(RUN / 'molecules.csv')
    h = mol[mol.conv == 'hidden']
    un = h[(h.EXT_struct_in_A | h.EXTB_struct_in_B) & ~h.EXT_reachable_AB].inchikey14.tolist()
    npx = C.with_convention(C.load_np(), 'hidden')
    pk = pd.read_parquet(C.ROOT / 'data/train.parquet', columns=['ingest_lib', 'ms2_mzs', 'ms2_normalized_intensities'],
                         filters=[('ingest_lib', '=', 'enveda-np-examples')]).reset_index(drop=True)
    npx['mz'], npx['it'] = pk.ms2_mzs, pk.ms2_normalized_intensities
    ext = pd.read_parquet(EXT, columns=['inchikey14', 'adduct', 'ionization_mode', 'source_library'])
    ext = ext[~ext.source_library.astype(str).str.contains('NIST', case=False)].copy()
    ext['mode'] = ['pos' if 'pos' in str(x).lower() else 'neg' for x in ext.ionization_mode]
    mb = pd.read_parquet(MB, columns=['inchikey', 'smiles', 'exact_mass', 'ion_mode', 'adduct', 'is_casmi_subset', 'mzs',
                                      'intensities', 'source_institution'])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].copy()
    mb['k14'] = [str(x)[:14] for x in mb.inchikey]
    mb['mode'] = ['pos' if 'pos' in str(x).lower() else 'neg' for x in mb.ion_mode]
    # 1) exact_mass quality of source B
    em = {s: (Descriptors.ExactMolWt(m) if (m := Chem.MolFromSmiles(s)) is not None else np.nan) for s in mb.smiles.unique()}
    mb['rdkit_mass'] = mb.smiles.map(em)
    diff = (mb.exact_mass.astype(float) - mb.rdkit_mass)
    bad = diff.abs() > 0.01
    qual = dict(rows=int(len(mb)), unique_smiles=int(mb.smiles.nunique()), rows_exact_mass_off_gt_0_01Da=int(bad.sum()),
                share=round(float(bad.mean()), 4), rows_off_gt_0_05Da=int((diff.abs() > 0.05).sum()),
                off_positive=int(((diff > 0.01)).sum()), off_negative=int(((diff < -0.01)).sum()),
                median_abs_off_Da=round(float(diff[bad].abs().median()), 3),
                by_institution=mb[bad].source_institution.value_counts().head(10).to_dict())
    # 2) the 16 unreachable truths: cause and best cosine against the truth's MassBank spectra of the same mode
    lfc, unc = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
    rows = []
    for k in un:
        g = npx[npx.inchikey14 == k]
        M = float(g.M.iloc[0])
        a, b = ext[ext.inchikey14 == k], mb[mb.k14 == k]
        tmodes, tads = {('pos' if p else 'neg') for p in g.pos}, set(g.adduct)
        b_mass_ok = {m: bool((np.abs(bb.exact_mass.astype(float) - M) <= 0.003).any()) for m, bb in b.groupby('mode')}
        a_adducts = {m: '|'.join(sorted({str(x) for x in aa.adduct})) for m, aa in a.groupby('mode')}
        if not (tmodes & (set(a_adducts) | set(b_mass_ok))):
            cause = 'polaridad'
        elif any(b_mass_ok.get(m) for m in tmodes) and not (tads & {'[M+H]+', '[M-H]-'}):
            cause = 'aducto_B'
        elif any(m in b_mass_ok and not b_mass_ok[m] for m in tmodes):
            cause = 'exact_mass_B'
        elif any(m in a_adducts for m in tmodes):
            cause = 'aducto_A'
        else:
            cause = 'otro'
        best = (0.0, 0, '', '')
        for _, s in g.iterrows():
            qm, qi = np.asarray(s.mz, float), np.asarray(s.it, float)
            ok = (qm > 0) & (qi > 0) & (qm <= s.prec + 0.5)
            o = np.argsort(qm[ok]); qm, qi = qm[ok][o], qi[ok][o]
            for _, r in b[b['mode'] == ('pos' if s.pos else 'neg')].iterrows():
                rm, ri = np.asarray(r.mzs, float), np.asarray(r.intensities, float)
                okr = (rm > 0) & (ri > 0)
                if okr.sum() < 3:
                    continue
                o = np.argsort(rm[okr]); c, n = cosine(qm, qi, rm[okr][o], ri[okr][o])
                if n >= 4 and c > best[0]:
                    best = (c, n, s.adduct, str(r.adduct))
        pm = sorted({round(Descriptors.ExactMolWt(unc.uncharge(lfc.choose(Chem.MolFromSmiles(x)))), 4) for x in b.smiles}) if len(b) else []
        rows.append(dict(inchikey14=k, cause=cause, M=round(M, 4), test_adducts='|'.join(sorted(tads)),
                         A_adducts_by_mode=json.dumps(a_adducts), B_exact_mass_ok_by_mode=json.dumps(b_mass_ok),
                         B_exact_masses='|'.join(str(round(float(x), 4)) for x in sorted(set(b.exact_mass.dropna()))[:4]),
                         B_parent_masses='|'.join(map(str, pm[:3])), best_cos_truth_B=round(best[0], 3), matched=best[1],
                         best_test_adduct=best[2], best_ref_adduct=best[3]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'extlib_unreachable16.csv', index=False)
    summ = dict(massbank_exact_mass_quality=qual, unreachable=int(len(d)), by_cause=d.cause.value_counts().to_dict(),
                truth_B_cos_ge_0_80=int((d.best_cos_truth_B >= 0.80).sum()),
                truth_B_cos_0_72_0_80=int(((d.best_cos_truth_B >= 0.72) & (d.best_cos_truth_B < 0.80)).sum()),
                note='Exploratorio, posterior a la corrida; coseno solo contra la propia verdad (sin senuelos ni fuente A, cuyos picos no estan en local).')
    (OUT / 'extlib_exploratorio.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
