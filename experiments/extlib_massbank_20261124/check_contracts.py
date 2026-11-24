"""EXTLIB-MB contract checks: the replica's constants match the text of ishan/cell_29 (read as text, not executed)."""
import sys
from pathlib import Path

C29 = Path(r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0'
           r'\scratchpad\w1\public_base\ishan\cell_29.py').read_text(encoding='utf-8', errors='replace')
fails = []
for needle, what in [
    ('TAU = 0.80', 'rank-1 cosine threshold 0.80'),
    ('TIER2_TAU = 0.72', 'rank-2 cosine threshold 0.72'),
    ('K_PEAKS = 4', 'at least 4 matched peaks'),
    ('def calc_cosine(qm, qi, rm, ri, tol=0.015):', 'fragment tolerance 0.015 Da'),
    ('qa, ra = np.sqrt(qi), np.sqrt(ri)', 'sqrt intensities on both sides'),
    ('pairs.sort(reverse=True)', 'greedy one-to-one by product'),
    ('ok = (m > 0) & (it > 0) & (m <= prec + 0.5)', 'query peaks mz > 0, it > 0, mz <= prec + 0.5'),
    ('tol = q_prec * 10e-6 + 0.002', 'precursor window 10 ppm + 0.002 Da'),
    ('if n_matched >= K_PEAKS and cos > best_match[0]:', 'strict > keeps the first best'),
    ('prec = nm + (1.007276 * mode)', 'source B synthetic precursor exact_mass + 1.007276*mode'),
    ("mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]", 'source B row filter'),
    ('if len(mz_p) < 3:', 'source B >= 3 peaks'),
    ('return abs(em - M) <= max(0.003, 10e-6 * M)', 'veto tolerance'),
]:
    ok = needle in C29
    print(('OK   ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)
print('ALL CONTRACTS PASS' if not fails else f'{len(fails)} FAILURES')
sys.exit(1 if fails else 0)
