"""EXP101 P-10b notebooks (base: pod2/run100_novt.ipynb = 0.532 without VT and STRAT):
  pod3/run100_lib085.ipynb : library guards MASS_LIB_TAU, EXTLIB_LIB_TAU, N1C_LIB_SHIELD 0.90 -> 0.85, NEON17 0.80 -> 0.85
  pod3/run100_lib080.ipynb : the same three 0.90 -> 0.80 (NEON17 already 0.80)
(e160 without KEEP1 is pod3/run100_e160nk.ipynb, from build_e160nk.py.) The analog knobs (TOP_NEIGHBOURS,
ANALOG_SLOTS) and AGREE_W only act through the VT agreement (ANALOG_MODE='dump'), which is undone in this base."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBS = {
    'lib085': [('MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.90', 'MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.85'),
               ('EXTLIB_LIB_TAU = 0.90', 'EXTLIB_LIB_TAU = 0.85'), ('N1C_LIB_SHIELD = 0.90', 'N1C_LIB_SHIELD = 0.85'),
               ('NEON17_LIB_SHIELD_TAU = 0.80', 'NEON17_LIB_SHIELD_TAU = 0.85')],
    'lib080': [('MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.90', 'MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.80'),
               ('EXTLIB_LIB_TAU = 0.90', 'EXTLIB_LIB_TAU = 0.80'), ('N1C_LIB_SHIELD = 0.90', 'N1C_LIB_SHIELD = 0.80')],
}
for tag, subs in SUBS.items():
    nb = json.loads((HERE / 'pod2/run100_novt.ipynb').read_text(encoding='utf-8'))
    for old, new in subs:
        hits = 0
        for c in nb['cells']:
            if c['cell_type'] != 'code':
                continue
            s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
            if old in s:
                hits += s.count(old)
                c['source'] = s.replace(old, new)
        assert hits == 1, (tag, old, hits)
    (HERE / f'pod3/run100_{tag}.ipynb').write_text(json.dumps(nb), encoding='utf-8')
    print(tag, 'ok')
