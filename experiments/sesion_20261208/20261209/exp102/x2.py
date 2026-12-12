"""EXP102 X-2: dump the last cell of Codex's candidate notebook, the one that would run in the kernel."""
import json
from pathlib import Path

NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\investigacion\codex\laboratorio\final_fragmentos_isomeros.ipynb')
nb = json.loads(NB.read_text(encoding='utf-8'))
cells = nb['cells']
print(f'{len(cells)} cells; sizes of the last 4:',
      [len(''.join(c.get('source', ''))) for c in cells[-4:]])
src = ''.join(cells[-1].get('source', ''))
print('=' * 100)
print(src)
