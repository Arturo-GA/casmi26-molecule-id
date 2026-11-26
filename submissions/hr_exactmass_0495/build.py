"""Genera el notebook privado: base publica 0.495 (taeyangg4, fijada por sha256) + el modelo de masa exacta (HR)
como tercer miembro del ensamble de scorers neuronales.

Por que se genera: el notebook publico pesa 900 KB y es de terceros; aqui solo se versionan el parche (hr_cell.py),
las fuentes propias (experiments/exactmass_prod_20261121/hr_model.py y hr_stage.py) y este script. El notebook
generado queda en kernel/ y no se sube a git.

Cambios sobre la base, todos comprobados por asercion:
  1. COMMIT_MODE: 'fast' -> el modo pedido ('smoke' ejecuta 12 moleculas visibles en el commit; el rerun de
     puntuacion ejecuta todo en cualquier modo).
  2. Celda nueva antes de la celda de ejecucion: escribe hr_model.py y hr_stage.py y define hr_member().
  3. Una linea en la celda de ejecucion, despues del ensamble 0.5 z(publico) + 0.5 z(ours): HR_INFO = hr_member().
Con --hr-weight 0 el notebook reproduce la base (control).

usage: .venv\\Scripts\\python.exe -I submissions\\hr_exactmass_0495\\build.py [--hr-weight 1.0] [--commit-mode smoke]
                                                                             [--slug casmi26-hr-exactmass-0495]
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / 'research/review_20261120/public'
BASES = {'taeyangg4_0495': ('taeyangg4_casmi26-lb-0-495-network-fr-p5-tail', 'casmi26-lb-0-495-network-fr-p5-tail.ipynb'),
         'kozykappa_0501': ('kozykappa_casmi26-0501-0502-e180x-npx', 'casmi26-0501-0502-e180x-npx.ipynb'),
         # public notebooks of 23-24 Nov (another branch of the same family; downloaded to research/external, not versioned):
         # they already run the commit in 'smoke' mode and carry their own NIST filter (EXTLIB_NIST_CLEAN = True)
         # Code tab, 24 Nov: pablo's notebook scores 0.506; ozertuu's '0.510+' is pablo's plus one E180X line and scores 0.505
         'pablo_0506': ('pablodiegoo_enveda-casmi26-starter-notebook', 'enveda-casmi26-starter-notebook.ipynb'),
         'ozertuu_0510': ('ozertuu_0-510-casmi26-dual-neural-physical-isomer', '0-510-casmi26-dual-neural-physical-isomer.ipynb'),
         # public 0.509 of 24 Nov: the 0.505 stack (kozykappa family, NIST-derived rows already dropped by its author) plus a
         # last cell that adds candidates from 47.7 M one-step derivatives of the pool; its commit mode is 'fast'
         'ishan_0509': ('ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products', 'casmi26-lb-0-509-47-7m-virtual-natural-products.ipynb')}
PLAIN_BASES = {'pablo_0506', 'ozertuu_0510', 'ishan_0509'}      # copied as they are: no HR member, no inserted filter; only cells appended at the end
PUBLIC_NEW = ROOT / 'research/external/public_bases_20261124'
EXP = ROOT / 'experiments/exactmass_prod_20261121'
HR_DATASET = 'jarturo/casmi26-hr-exactmass'
EP_DATASET = 'jarturo/casmi26-eprior'          # small, separate: a new forward model does not re-upload the 1.1 GB of HR
ICE_DATASET = 'hjyact/casmi26-timstof-iceberg'  # public (MIT): timsTOF fine-tuned ICEBERG re-ranker
MIST_DATASET = 'jarturo/casmi26-mist-ft'        # private: fine-tuned MIST encoder (public MIT checkpoint + competition spectra) and its inference code
GEN_BODY_DATASET = 'jarturo/casmi26-gen-insert'     # private: the code of the GEN cell (notebooks at Kaggle's 1 MiB source limit) and, since 24 Nov,
                                                    # the generator's offline environment: wheels313.tar, frigid_src.tar, safes.tar
# Kaggle refuses submissions from notebooks that attach a NON-VERSIONED dataset ("Submission not allowed: Your Notebook uses
# non-versioned datasets [/datasets/heliosli/casmi26-frigid-e1]", 24 Nov): the public dataset the environment came from cannot be
# mounted, so its public third-party content was copied unchanged into our own dataset (gen/fetch_frigid_env.py).
GEN_DATASETS = ['kvswim/frigidckpts-casmi26']    # public, versioned: the original FRIGID-base checkpoint of Zenodo 23543494 (same byte size as the release)
# Private one-line fixes to the 0.509 base (ishan_0509 only), found by the A2(a) audit and the EXTLIB-MB replica of 24 Nov
# (experiments/a2_diez_aductos_20261124, experiments/extlib_massbank_20261124). Each (old, new) must occur exactly once.
FIXES = {
    # mass prior (cell 9): the band was fitted on the train convention; the hidden test's electron correction moves the
    # truths' ppm up. Centre -0.75 with free band 3.75 and leader rule 5.75 keeps the lower edges and penalises 9 NP truths
    # in both conventions (16 train / 27 hidden with the original band)
    'mass_prior': [
        ("MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W = -1.5, 3.0, 8.0, 0.15",
         "# private fix (A2a, 24 Nov): band fitted on the train convention (-1.5 +- 3, lead 5), widened to also cover the\n"
         "# electron-corrected masses of the hidden test\n"
         "MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W = -0.75, 3.75, 8.0, 0.15"),
        ("MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.9", "MASS_LEAD_OFF, MASS_LIB_TAU = 5.75, 0.9")],
    # external library, source B (cell 29): 12.5 % of the MassBank rows hold the average molecular weight in exact_mass;
    # the neutral mass of every row now comes from its SMILES (rows whose SMILES does not parse are skipped, as in the replica)
    'massbank': [
        ("            for row in mb_df.itertuples(index=False):\n",
         "            # private fix (EXTLIB-MB, 24 Nov): 12.5 % of these rows (mostly RIKEN, ReSpect, NPDepo) hold the AVERAGE molecular\n"
         "            # weight in exact_mass, so their synthetic precursor never fell in the window. The neutral mass now comes from the\n"
         "            # SMILES (monoisotopic, RDKit ExactMolWt, as the mass veto below); exact_mass only if RDKit cannot be imported.\n"
         "            _mb_w = {}\n"
         "            try:\n"
         "                from rdkit import Chem as _mbC, RDLogger as _mbL\n"
         "                from rdkit.Chem.Descriptors import ExactMolWt as _mbW\n"
         "                _mbL.DisableLog('rdApp.*')\n"
         "            except Exception:\n"
         "                _mbC = None\n"
         "\n"
         "            def _mb_nm(row):\n"
         "                if _mbC is None:\n"
         "                    return float(row.exact_mass)\n"
         "                s = str(row.smiles)\n"
         "                if s not in _mb_w:\n"
         "                    m = _mbC.MolFromSmiles(s)\n"
         "                    _mb_w[s] = float(_mbW(m)) if m is not None else None\n"
         "                return _mb_w[s]\n"
         "\n"
         "            for row in mb_df.itertuples(index=False):\n"),
        ("                    nm = float(row.exact_mass)\n",
         "                    nm = _mb_nm(row)\n"
         "                    if nm is None:\n"
         "                        continue\n")],
    # virtual natural-product tier (last cell): vt_core's window floor ERR_LO is -3.0 ppm; the electron correction of the
    # hidden test lowers positive-mode targets, so 9 NP truths fell below it (3 with -4.6). vt_core takes cfg over its defaults.
    'vt_lo': [
        ("VT_CFG = {'BUDGET_S': 6000,",
         "# private fix (A2a, 24 Nov): window floor -4.6 ppm instead of vt_core's -3.0 (the hidden test's electron correction\n"
         "# lowers positive-mode targets by 1.5-2.7 ppm)\n"
         "VT_CFG = {'ERR_LO': -4.6, 'BUDGET_S': 6000,")],
}
# One-change probe variants on top of FIX3 (26-nov, experiments/fix3_variants_20261126/PROTOCOL.txt). Same mechanism as FIXES.
FIXES.update({
    # APRIOR may change rank 1 (public 'What Moved the Board' notebook: +0.001 on the 0.498 base, +0.004 on the 0.501 base)
    'ap_keep1f': [("_AP_KEEP1 = True", "_AP_KEEP1 = False")],
    # reproducible VT: no third-party weights without a published recipe (scorer-v2, x1full, vtlp); pair with --drop-datasets
    'vt_repro': [("'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375]], "
                  "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}",
                  "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.0}  # private variant REPRO: no scorer-v2 / x1full / vtlp (no published recipe)")],
})
# Fixes inside the base64 files of the VT cell (_VT_FILES): (file, old bytes, new bytes), each old must occur once
B64_FIXES = {
    # A1 (A2(b), 26-nov): the per-polarity merged FPNet item uses only the spectra of the modal adduct
    'vt_a1': ('vt_core.py',
              b"        grp = [s for s in spectra if s['mode'] == md]\n        if not grp:\n            continue\n",
              b"        grp = [s for s in spectra if s['mode'] == md]\n        if not grp:\n            continue\n"
              b"        _a = [s['adduct'] for s in grp]; _m = max(_a, key=_a.count); grp = [s for s in grp if s['adduct'] == _m]  # A1 (ours)\n"),
}
ANCHOR_RUN = "    BUNDLE = OURS_BUNDLE\n    if not NEURAL_OK:"
ANCHOR_ENS = "print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
ANCHOR_MODE = "COMMIT_MODE = 'fast'"


def src(cell):
    return ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hr-weight', type=float, default=1.0)
    ap.add_argument('--commit-mode', default='smoke', choices=['smoke', 'fast'])
    ap.add_argument('--slug', default='casmi26-hr-exactmass-0495')
    ap.add_argument('--out', default='kernel')
    ap.add_argument('--base', default='taeyangg4_0495', choices=sorted(BASES))
    ap.add_argument('--w-top', type=float, default=None, help='leader weight of the consensus (base: 0.25)')
    ap.add_argument('--no-nist-filter', action='store_true', help='do NOT drop NIST-derived rows of the external library (only to reproduce the runs of 21-22 Nov)')
    ap.add_argument('--eprior', action='store_true', help='add the EPRIOR cell (acquisition-profile prior)')
    ap.add_argument('--eprior-lam', default=None, help='JSON with the group weights (default: those of ep_cell.py)')
    ap.add_argument('--eprior-free-leader', action='store_true', help='EP_KEEP1 = False')
    ap.add_argument('--eprior-challenge', default=None, help='JSON: hr_margin, ep_margin, lib_protect (leader moves only when HR and EPRIOR agree)')
    ap.add_argument('--truncate', type=int, default=0, help='diagnostic: keep only the first K candidates of every final list (0 = off)')
    ap.add_argument('--doclead', type=float, default=0.0, help='probe: documentation prior at leader level in the final layer (weight DL_MU; 0 = off)')
    ap.add_argument('--doclead-k', type=int, default=5, help='probe: challengers come from the first K of the base order')
    ap.add_argument('--doclead-tier', action='store_true', help='probe: documentation of candidates outside the pool from the public PubChem tier arrays')
    ap.add_argument('--ice', default=None, choices=['safe', 'free'], help='probe: timsTOF fine-tuned ICEBERG re-orders the first N of every list (public dataset); safe keeps the leader')
    ap.add_argument('--ice-w', type=float, default=0.5, help='probe: weight of the ICE rank in the fusion')
    ap.add_argument('--ice-topn', type=int, default=10, help='probe: how many candidates of each list are scored')
    ap.add_argument('--ice-ckpt', default='tims_ft3', help='probe: checkpoint(s), comma separated (ranks are averaged)')
    ap.add_argument('--ice-pos', default='pre_npx', choices=['pre_npx', 'end'], help='probe: before the NPX/E180X layers (they keep the last word) or last')
    ap.add_argument('--ice-score-n', type=int, default=0, help='probe: candidates that get a timsTOF ICEBERG score (default: the fusion window)')
    ap.add_argument('--ice-pipe', action='store_true', help="probe: add the notebook's own GLACIER/ICEBERG scores as a second voter (with --ice-ckpt '' it is the only one)")
    ap.add_argument('--mist', default=None, choices=['safe', 'swap', 'swap+safe', 'free'], help='probe: MIST encoder votes on the first N of every list (safe keeps the leader; swap only moves the leader by a margin)')
    ap.add_argument('--mist-w', type=float, default=0.5, help='probe: weight of the MIST rank in the fusion')
    ap.add_argument('--mist-topn', type=int, default=10, help='probe: how many candidates of each list are scored')
    ap.add_argument('--mist-margin', type=float, default=0.2, help='probe: score advantage over the leader needed to take the lead (swap modes)')
    ap.add_argument('--mist-tau', type=float, default=0.0, help='probe: minimum score of the challenger (swap modes)')
    ap.add_argument('--mist-ckpt', default='mist_ft.pt', help='probe: checkpoint file inside the MIST dataset')
    ap.add_argument('--mist-protect', default='Q2', choices=['none', 'Q1', 'Q2'], help='probe: leaders the voter may not challenge (Q2 = inserted by the spectral-library layer; Q1 = changed by it)')
    ap.add_argument('--mist-pos', default='end', choices=['pre_npx', 'end'], help='probe: last (default: the control list is the input) or before the NPX/E180X layers')
    ap.add_argument('--gen', type=float, default=None, help='probe: insert one FRIGID structure (our MIST fingerprint, leader formula) at rank 2 when its Tanimoto to the predicted fingerprint reaches this value')
    ap.add_argument('--gen-samples', type=int, default=32, help='probe: samples per molecule (multiples of 32)')
    ap.add_argument('--gen-order', default='sim', choices=['sim', 'freq'], help='probe: generated structures ranked by similarity (default) or by frequency first')
    ap.add_argument('--gen-promote', action='store_true', help='probe: a generated structure already in the list below rank 2 is moved up to rank 2')
    ap.add_argument('--gen-max-heavy', type=int, default=0, help='probe: no insertion above this number of heavy atoms (0 = no limit)')
    ap.add_argument('--gen-margin', type=float, default=None, help='probe: the MIST score of the generated structure must beat the best of the first 10 by this margin')
    ap.add_argument('--gen-budget-s', type=int, default=7200, help='probe: seconds the generation may take')
    ap.add_argument('--gen-deadline-h', type=float, default=8.0, help='probe: generation stops at this hour of the session at the latest')
    ap.add_argument('--gen-in-dataset', action='store_true', help='probe: keep the GEN code in the private dataset and put only a loader cell (sha256-pinned) in the notebook')
    ap.add_argument('--gen-stratum', default='all', choices=['all', 'restpos'], help="probe: 'restpos' = only the lists the virtual natural-product tier leaves alone (no library match >= 0.825, leader untouched by the library layer, positive spectra only)")
    ap.add_argument('--fixes', default='', help='comma list of private one-line fixes to the 0.509 base: ' + ','.join(list(FIXES) + list(B64_FIXES)))
    ap.add_argument('--drop-datasets', default='', help='comma list of base dataset sources NOT to mount (each must be in the base metadata)')
    args = ap.parse_args()
    plain = args.base in PLAIN_BASES
    fixes = [f for f in args.fixes.split(',') if f]
    assert all(f in FIXES or f in B64_FIXES for f in fixes), fixes
    drop = [d for d in args.drop_datasets.split(',') if d]
    assert not fixes or args.base == 'ishan_0509', 'the fixes are written against the 0.509 base'
    SRC = (PUBLIC_NEW if plain else PUBLIC) / BASES[args.base][0]
    NB = SRC / BASES[args.base][1]
    raw = NB.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    pin = HERE / ('BASE_SHA256.txt' if args.base == 'taeyangg4_0495' else f'BASE_SHA256_{args.base}.txt')
    if pin.is_file():
        assert pin.read_text().strip() == sha, 'el notebook base cambio: revisar antes de regenerar'
    else:
        pin.write_text(sha + '\n')
    nb = json.loads(raw.decode('utf-8'))
    cells = nb['cells']
    code = [i for i, c in enumerate(cells) if c['cell_type'] == 'code']
    if plain:
        # the notebook is kept byte for byte; these assertions are the only "changes" and they change nothing
        assert args.hr_weight == 0 and not args.eprior and not args.ice and not args.doclead and args.w_top is None, 'plain bases take only --mist/--gen/--truncate/--fixes'
        want = "COMMIT_MODE = 'smoke'" if args.commit_mode == 'smoke' else "COMMIT_MODE = 'fast'"
        hits = [(i, m) for i in code for m in ("COMMIT_MODE = 'smoke'", "COMMIT_MODE = 'fast'") if m in src(cells[i])]
        assert len(hits) == 1 and src(cells[hits[0][0]]).count(hits[0][1]) == 1, hits
        if hits[0][1] != want:                       # only the commit run changes: the scoring rerun always runs in full
            cells[hits[0][0]]['source'] = src(cells[hits[0][0]]).replace(hits[0][1], want)
        hits = [hits[0][0]]
        nist = sum("EXTLIB_NIST_CLEAN = True" in src(cells[i]) for i in code) + sum("str.contains('NIST'" in src(cells[i]) for i in code)
        assert args.no_nist_filter or nist >= 1, 'the base does not carry a NIST filter'
        i_mode = i_run = hits[0]
        shas = None
        for f in [f for f in fixes if f in B64_FIXES]:   # inside the base64-embedded files of the VT cell
            import base64 as _b64
            fname, old_b, new_b = B64_FIXES[f]
            key = "_VT_FILES = {'" + fname + "': '" if fname == 'vt_core.py' else "'" + fname + "': '"
            hit = [i for i in code if key in src(cells[i])]
            assert len(hit) == 1, (f, hit)
            t0 = src(cells[hit[0]])
            s0 = t0.index(key) + len(key)
            enc = t0[s0:t0.index("'", s0)]
            raw_f = _b64.b64decode(enc)
            assert raw_f.count(old_b) == 1, (f, raw_f.count(old_b))
            new_f = raw_f.replace(old_b, new_b)
            compile(new_f.decode('utf-8'), f'{fname}_{f}', 'exec')
            new_enc = _b64.b64encode(new_f).decode('ascii')
            assert t0.count(enc) == 1
            t1 = t0.replace(enc, new_enc)
            compile(t1, f'fix_{f}_cell_{hit[0]}', 'exec')
            cells[hit[0]]['source'] = t1
        for f in [f for f in fixes if f in FIXES]:   # the only code changes to a plain base: exact, asserted, compiled
            for old, new in FIXES[f]:
                hit = [i for i in code if old in src(cells[i])]
                assert len(hit) == 1 and src(cells[hit[0]]).count(old) == 1, (f, old[:60], hit)
                t0 = src(cells[hit[0]])
                t1 = t0.replace(old, new)
                compile(t0, f'base_cell_{hit[0]}', 'exec')
                compile(t1, f'fix_{f}_cell_{hit[0]}', 'exec')
                cells[hit[0]]['source'] = t1
    else:
        i_mode = [i for i in code if ANCHOR_MODE in src(cells[i])]
        i_run = [i for i in code if ANCHOR_RUN in src(cells[i])]
        assert len(i_mode) == 1 and len(i_run) == 1, (i_mode, i_run)
        i_mode, i_run = i_mode[0], i_run[0]
    if not plain:
        # 0b. DOCLEAD probe: leader-level documentation prior inside the public final layer (pxm_merge)
        if args.doclead > 0:
            a_pin = "        if PIN_OLD_LEADER and p[0] != v[0] and v[0] in rest and rest[0] != v[0]:" + chr(10)
            a_top = 'LIB_MAX = {}' + chr(10)
            block = (HERE / 'dl_block.py').read_text(encoding='utf-8')
            hit = [i for i in code if 'def pxm_merge(' in src(cells[i])]
            assert len(hit) == 1, hit
            tt = src(cells[hit[0]])
            assert tt.count(a_pin) == 1 and tt.startswith(a_top), 'final-layer anchors not found'
            tt = (a_top + f'DL_MU, DL_K, DL_TIER = {args.doclead!r}, {args.doclead_k!r}, {bool(args.doclead_tier)!r}          # DOCLEAD probe (private addition)'
                  + chr(10) + tt[len(a_top):])
            tt = tt.replace(a_pin, block + a_pin)
            a_call = '    merged_tuples, counts = pxm_merge(*frames, pop_map=pop_map, spec_map=spec_map, np_map=np_map, nf_evidence=evidence_by_mid)' + chr(10)
            assert tt.count(a_call) == 1, 'final-layer call anchor not found'
            tt = tt.replace(a_call, (HERE / 'dl_tier_block.py').read_text(encoding='utf-8') + a_call)
            compile(tt, 'final_layer_doclead', 'exec')
            cells[hit[0]]['source'] = tt
        # 1. commit mode
        s = src(cells[i_mode])
        assert s.count(ANCHOR_MODE) == 1
        cells[i_mode]['source'] = s.replace(ANCHOR_MODE, f"COMMIT_MODE = '{args.commit_mode}'")
        # 0. compliance (host rule, discussion 750330: NIST and its derivatives are not permitted): drop the NIST-derived
        #    reference rows of the external spectral library, as the public compliant notebooks do (kchuang's filter)
        nist_cells = []
        if not args.no_nist_filter:
            nl = chr(10)
            anchor = "            meta_df = pd.read_parquet(meta_hits[0])" + nl
            add = nl.join([
                "            # compliance filter (host rule 750330): drop NIST-derived reference rows; the index is kept, so",
                "            # ext_mz.npy / ext_in.npy stay aligned with the rows that remain",
                "            _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)",
                "            print(f'[apex-extlib] compliance: excluded_rows={int(_nist.sum())}')",
                "            meta_df = meta_df[~_nist].copy()", ""])
            for i in code:
                t = src(cells[i])
                if anchor in t and 'compliance: excluded_rows' not in t:
                    assert t.count(anchor) == 1
                    cells[i]['source'] = t.replace(anchor, anchor + add)
                    nist_cells.append(i)
            assert len(nist_cells) == 1 or any('compliance: excluded_rows' in src(cells[i]) for i in code), 'external-library cell not found'
        if args.w_top is not None:
            s = src(cells[i_mode])
            line = 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)'
            assert s.count(line) == 1
            cells[i_mode]['source'] = s.replace(line, f'CUSTOM = dict(w_top={args.w_top!r}, w_mid=0.75, rescue=0)')
        # 3. one line in the run cell (after the base ensemble, before outsiders and consensus)
        s = src(cells[i_run])
        assert s.count(ANCHOR_RUN) == 1 and s.count(ANCHOR_ENS) == 1 and s.index(ANCHOR_ENS) < s.index(ANCHOR_RUN)
        cells[i_run]['source'] = s.replace(ANCHOR_RUN, '    HR_INFO = hr_member()\n' + ANCHOR_RUN)
        # 2. new cell with the embedded sources
        sources = {n: (EXP / n).read_text(encoding='utf-8') for n in ('hr_model.py', 'hr_stage.py')}
        shas = {n: hashlib.sha256(t.encode('utf-8')).hexdigest() for n, t in sources.items()}
        cell = (HERE / 'hr_cell.py').read_text(encoding='utf-8')
        assert cell.count('__HR_SOURCES__') == 1 and cell.count('__HR_SHA256__') == 1
        cell = cell.replace('__HR_SOURCES__', repr(sources)).replace('__HR_SHA256__', repr(shas))
        w_line = 'NEURAL_WEIGHTS = dict(public=1.0, ours=1.0, hr=1.0)'
        assert cell.count(w_line) == 1
        cell = cell.replace(w_line, f'NEURAL_WEIGHTS = dict(public=1.0, ours=1.0, hr={args.hr_weight!r})')
        compile(cell, 'hr_cell', 'exec')
        new_cell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell}
        head = {'cell_type': 'markdown', 'metadata': {}, 'source': (
            '# Privado: base publica 0.495 + scorer de masa exacta (HR) en el ensamble neuronal\n\n'
            f'Copia privada del notebook publico `{BASES[args.base][0]}` '
            f'(sha256 `{sha[:16]}`), con tres cambios: modo de commit `{args.commit_mode}`, una celda nueva que define '
            f'`hr_member()` y una linea que la llama despues del ensamble de la base. Peso de HR: `{args.hr_weight}`; w_top: `{args.w_top}` '
            f'Filtro de cumplimiento (regla 750330, sin filas derivadas de NIST en la biblioteca externa): `{not args.no_nist_filter}`. '
            '(0 = base sin cambios). Todo lo demas es del autor original y de los autores que el acredita abajo.\n')}
        cells.insert(i_run, new_cell)
    if plain:
        head = {'cell_type': 'markdown', 'metadata': {}, 'source': (
            '# Privado: copia del notebook publico ' + BASES[args.base][0] + '\n\n'
            + (f'Copia privada (sha256 del original `{sha[:16]}`) con arreglos privados de una linea: `{",".join(fixes)}` '
               '(comentados en su sitio como "private fix"). ' if fixes else
               f'Copia privada sin cambios de codigo (sha256 del original `{sha[:16]}`). ')
            + 'Lo unico anadido son las celdas del final, si las hay: '
            f'MIST `{args.mist}`, generacion `{args.gen}`, corte `{args.truncate}`. El filtro NIST es el del propio notebook (`EXTLIB_NIST_CLEAN = True`). '
            'Todo lo demas es de sus autores y de los que ellos acreditan abajo.\n')}
    ep_shas = None
    if args.eprior:
        EPX = ROOT / 'experiments/eprior_20261122'
        ep_sources = {n: (EPX / n).read_text(encoding='utf-8') for n in ('ep_model.py', 'ep_stage.py')}
        ep_shas = {n: hashlib.sha256(t.encode('utf-8')).hexdigest() for n, t in ep_sources.items()}
        ep = (HERE / 'ep_cell.py').read_text(encoding='utf-8')
        assert ep.count('__EP_SOURCES__') == 1 and ep.count('__EP_SHA256__') == 1
        ep = ep.replace('__EP_SOURCES__', repr(ep_sources)).replace('__EP_SHA256__', repr(ep_shas))
        if args.eprior_lam:
            line = "EP_LAM = dict(PATTERN=0.0, ENERGY=0.35, SHAPE=0.25, ABS=0.45, RATIO=0.17)"
            assert ep.count(line) == 1
            ep = ep.replace(line, 'EP_LAM = ' + repr(json.loads(args.eprior_lam)))
        if args.eprior_challenge:
            assert ep.count('EP_CHALLENGE = None') == 1
            ep = ep.replace('EP_CHALLENGE = None', 'EP_CHALLENGE = ' + repr(json.loads(args.eprior_challenge)))
        if args.eprior_free_leader:
            assert ep.count('EP_KEEP1 = True') == 1
            ep = ep.replace('EP_KEEP1 = True', 'EP_KEEP1 = False')
        compile(ep, 'ep_cell', 'exec')
        ep_cell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': ep}
        anchor = '# ===== Ours: APRIOR - adduct-pattern prior'
        hits = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and anchor in src(c)]
        assert len(hits) <= 1
        if hits:                                   # bases with the public adduct prior: right after it
            cells.insert(hits[0] + 1, ep_cell)
        else:                                      # otherwise: last layer of the notebook
            cells.append(ep_cell)
    if args.ice:
        ic = (HERE / 'ice_cell.py').read_text(encoding='utf-8')
        line = "ICE_MODE, ICE_W, ICE_TOPN, ICE_CKPT, ICE_TIMEOUT_S = 'safe', 0.5, 10, 'tims_ft3', 3600"
        line2 = "ICE_SCORE_N, ICE_PIPE = 10, False"
        assert ic.count(line) == 1 and ic.count(line2) == 1
        assert args.ice_ckpt or args.ice_pipe, 'no voter: give --ice-ckpt and/or --ice-pipe'
        score_n = int(args.ice_score_n or args.ice_topn)
        assert score_n >= int(args.ice_topn)
        ic = ic.replace(line, f"ICE_MODE, ICE_W, ICE_TOPN, ICE_CKPT, ICE_TIMEOUT_S = {args.ice!r}, {args.ice_w!r}, {int(args.ice_topn)!r}, {args.ice_ckpt!r}, 3600")
        ic = ic.replace(line2, f"ICE_SCORE_N, ICE_PIPE = {score_n!r}, {bool(args.ice_pipe)!r}")
        compile(ic, 'ice_cell', 'exec')
        ice_cell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': ic}
        anchor = '# ===== ours: NPX - learned natural-product likeness'
        hits = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and anchor in src(c)]
        assert len(hits) <= 1
        if hits and args.ice_pos == 'pre_npx':     # NPX and E180X run after it and keep the last word
            cells.insert(hits[0], ice_cell)
        else:
            cells.append(ice_cell)
    if args.mist:
        mc = (HERE / 'mist_cell.py').read_text(encoding='utf-8')
        line = "MIST_MODE, MIST_W, MIST_TOPN, MIST_MARGIN, MIST_TAU = 'safe', 0.5, 10, 0.2, 0.0"
        line2 = "MIST_CKPT, MIST_BUDGET_S = 'mist_ft.pt', 1500"
        assert mc.count(line) == 1 and mc.count(line2) == 1
        mc = mc.replace(line, f"MIST_MODE, MIST_W, MIST_TOPN, MIST_MARGIN, MIST_TAU = {args.mist!r}, {args.mist_w!r}, {int(args.mist_topn)!r}, {args.mist_margin!r}, {args.mist_tau!r}")
        mc = mc.replace(line2, f"MIST_CKPT, MIST_BUDGET_S = {args.mist_ckpt!r}, 1500")
        line3 = "MIST_PROTECT = 'Q2'"
        assert mc.count(line3) == 1
        mc = mc.replace(line3, f"MIST_PROTECT = {args.mist_protect!r}")
        compile(mc, 'mist_cell', 'exec')
        mist_cell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': mc}
        anchor = '# ===== ours: NPX - learned natural-product likeness'
        hits = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and anchor in src(c)]
        assert len(hits) <= 1
        if hits and args.mist_pos == 'pre_npx':
            cells.insert(hits[0], mist_cell)
        else:
            cells.append(mist_cell)
    gen_shas = None
    if args.gen is not None:
        import base64
        gc = (HERE / 'gen_cell.py').read_text(encoding='utf-8')
        worker = (HERE / 'gen' / 'gen_worker.py').read_text(encoding='utf-8')
        trees = (ROOT / 'experiments/gen_insert_20261123/kaggle/len_trees.npz').read_bytes()
        gen_shas = dict(worker=hashlib.sha256(worker.encode('utf-8')).hexdigest(), len_trees=hashlib.sha256(trees).hexdigest())
        line = "GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = 0.7, 32, 'sim', False, 0, None"
        line2 = 'GEN_BUDGET_S, GEN_DEADLINE_H = 7200, 8.0'
        line3 = "GEN_STRATUM = 'all'"
        assert gc.count(line) == 1 and gc.count(line2) == 1 and gc.count(line3) == 1 and gc.count('__GEN_WORKER__') == 1 and gc.count('__GEN_LEN_B64__') == 1
        new1 = f'GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = {args.gen!r}, {int(args.gen_samples)!r}, {args.gen_order!r}, {bool(args.gen_promote)!r}, {int(args.gen_max_heavy)!r}, {args.gen_margin!r}'
        new2 = f'GEN_BUDGET_S, GEN_DEADLINE_H = {int(args.gen_budget_s)!r}, {args.gen_deadline_h!r}'
        new3 = f'GEN_STRATUM = {args.gen_stratum!r}'
        if args.gen_in_dataset:
            # the body with the default parameter lines goes to the dataset folder; the notebook gets a small loader that
            # checks its sha256, swaps the three parameter lines and runs it
            body = gc.replace('__GEN_WORKER__', repr(worker)).replace('__GEN_LEN_B64__', repr(base64.b64encode(trees).decode('ascii')))
            compile(body, 'gen_cell_body', 'exec')
            ddir = ROOT / 'datasets' / 'casmi26-gen-insert'
            ddir.mkdir(parents=True, exist_ok=True)
            old = (ddir / 'gen_cell_body.py').read_text(encoding='utf-8') if (ddir / 'gen_cell_body.py').is_file() else None
            if old != body:
                (ddir / 'gen_cell_body.py').write_text(body, encoding='utf-8', newline='\n')
            gen_shas['body'] = hashlib.sha256(body.encode('utf-8')).hexdigest()
            lc = (HERE / 'gen_loader_cell.py').read_text(encoding='utf-8')
            assert lc.count('__GEN_PARAMS__') == 1 and lc.count('__GEN_BODY_SHA__') == 1
            lc = lc.replace('__GEN_PARAMS__', repr([(line, new1), (line2, new2), (line3, new3)])).replace('__GEN_BODY_SHA__', repr(gen_shas['body']))
            compile(lc, 'gen_loader_cell', 'exec')
            cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': lc})
            gc = None
        else:
            gc = gc.replace(line3, new3)
        assert args.gen_samples % 32 == 0 and args.gen_samples >= 32
        if gc is not None:
            gc = gc.replace(line, new1)
            gc = gc.replace(line2, new2)
            gc = gc.replace('__GEN_WORKER__', repr(worker)).replace('__GEN_LEN_B64__', repr(base64.b64encode(trees).decode('ascii')))
            compile(gc, 'gen_cell', 'exec')
            cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': gc})      # always last: after every other layer
    nl_ = chr(10)
    if args.truncate:
        tr = nl_.join([
            '# -- Private diagnostic: keep only the first K candidates of every final list. The score of this version',
            '#    against the same notebook without the cut tells how much of the MRR comes from the first K places.',
            'import shutil as _sh',
            'from pathlib import Path as _P',
            'import pandas as _pd',
            f'TRUNCATE_K = {int(args.truncate)}',
            '_sub = _P("/kaggle/working/submission.csv")',
            '_full = _P(f"/kaggle/working/submission_full_before_top{TRUNCATE_K}.csv")',
            '_d = _pd.read_csv(_sub, dtype=str, keep_default_na=False)',
            'assert list(_d.columns) == ["molecule_id", "smiles"]',
            '_sh.copyfile(_sub, _full)',
            '_d["smiles"] = _d.smiles.map(lambda s: ";".join(s.split(";")[:TRUNCATE_K]))',
            '_d.to_csv(_sub, index=False)',
            'print(f"TRUNCATED submission.csv to the first {TRUNCATE_K} candidates per molecule ({len(_d)} rows)", flush=True)', ''])
        compile(tr, 'truncate_cell', 'exec')
        cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': tr})
    cells.insert(0, head)
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    out = HERE / args.out
    out.mkdir(exist_ok=True)
    name = f'{args.slug}.ipynb'
    (out / name).write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')
    # what `kaggle kernels push` actually sends: the CLI json.loads the file and re-serialises it with json.dumps
    # (ensure_ascii=True), so non-ASCII text grows to \uXXXX escapes (FIX3: 1,042,934 B on disk, 1,047,610 B pushed; 26-nov review)
    pushed = len(json.dumps(nb).encode('utf-8'))
    assert pushed < 1048576, f'notebook too large once the Kaggle CLI re-serialises it: {pushed} B >= 1048576 B'
    base_meta = json.loads((SRC / 'kernel-metadata.json').read_text(encoding='utf-8'))
    assert all(d in base_meta['dataset_sources'] for d in drop), ('not a base dataset source', drop)
    meta = {
        'id': f'jarturo/{args.slug}', 'title': args.slug, 'code_file': name, 'language': 'python',
        'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [d for d in base_meta['dataset_sources'] if d and d not in drop] + ([HR_DATASET] if args.hr_weight > 0 else []) + ([EP_DATASET] if args.eprior else [])
                           + ([ICE_DATASET] if args.ice and args.ice_ckpt else []) + ([MIST_DATASET] if args.mist or args.gen is not None else [])
                           + (GEN_DATASETS + [GEN_BODY_DATASET] if args.gen is not None else []),
        'kernel_sources': base_meta['kernel_sources'], 'competition_sources': base_meta['competition_sources'],
        'model_sources': [], 'docker_image_pinning_type': 'original', 'docker_image': base_meta['docker_image'],
        'machine_shape': base_meta.get('machine_shape', 'NvidiaTeslaT4')}
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    (out / 'BUILD.json').write_text(json.dumps(dict(base=args.base, base_sha256=sha, fixes=fixes, drop_datasets=drop, pushed_bytes=pushed, pushed_margin=1048576 - pushed, nist_filter=not args.no_nist_filter, hr_weight=args.hr_weight, w_top=args.w_top, commit_mode=args.commit_mode,
                                                    hr_sources_sha256=shas, eprior_sources_sha256=ep_shas, eprior_lam=args.eprior_lam, eprior_free_leader=args.eprior_free_leader, truncate=args.truncate, doclead=args.doclead, doclead_k=args.doclead_k, doclead_tier=bool(args.doclead_tier), eprior_challenge=args.eprior_challenge, ice=args.ice, ice_w=args.ice_w, ice_topn=args.ice_topn, ice_ckpt=args.ice_ckpt, ice_pos=args.ice_pos, ice_score_n=args.ice_score_n, ice_pipe=bool(args.ice_pipe), mist=args.mist, mist_w=args.mist_w, mist_topn=args.mist_topn, mist_margin=args.mist_margin, mist_tau=args.mist_tau, mist_ckpt=args.mist_ckpt, mist_pos=args.mist_pos, mist_protect=args.mist_protect, gen=args.gen, gen_samples=args.gen_samples, gen_order=args.gen_order, gen_promote=bool(args.gen_promote), gen_max_heavy=args.gen_max_heavy, gen_margin=args.gen_margin, gen_budget_s=args.gen_budget_s, gen_deadline_h=args.gen_deadline_h, gen_stratum=args.gen_stratum, gen_in_dataset=bool(args.gen_in_dataset), gen_sources_sha256=gen_shas, cells=len(cells), run_cell=i_run + 2,
                                                    notebook_sha256=hashlib.sha256((out / name).read_bytes()).hexdigest()),
                                               indent=1), encoding='utf-8')
    print('generado', out / name, (out / name).stat().st_size, 'bytes en disco,', pushed, f'al subir (margen {1048576 - pushed}); celda de ejecucion', i_run + 2, '; fuentes', shas, (f'; arreglos privados {fixes}' if fixes else ('; base sin cambios de codigo' if plain else '')))


if __name__ == '__main__':
    main()
