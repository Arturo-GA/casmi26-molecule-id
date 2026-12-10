"""EXP98: replay notebook (np92 run: forced panel rerun + layers orchestrator) with cosmorin's Iter17 cell inserted
exactly where the 0.532 notebook has it (right before the base's last code cell)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / 'np92_run.ipynb').read_text(encoding='utf-8'))
last = (HERE / 'base_last_cell.py').read_text(encoding='utf-8')
it17 = (HERE / 'iter17_cell.py').read_text(encoding='utf-8')
idx = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and ''.join(c['source']) == last]
assert len(idx) == 1, idx
nb['cells'].insert(idx[0], {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                            'source': it17.splitlines(keepends=True)})
(HERE / 'run607.ipynb').write_text(json.dumps(nb), encoding='utf-8')
print('inserted at', idx[0], 'cells', len(nb['cells']))
