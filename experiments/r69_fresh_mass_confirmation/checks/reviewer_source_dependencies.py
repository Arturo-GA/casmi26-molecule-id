"""Stdlib-only inspection of pinned source; never executes notebook/model code."""
import ast
import base64
import builtins
import hashlib
import json
import symtable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'experiments/r61_full_base_bridge96/upload/public_0480.ipynb'
SOURCE_SHA = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    assert sha(SOURCE.read_bytes()) == SOURCE_SHA
    outer = json.loads(SOURCE.read_text(encoding='utf-8'))
    tree = ast.parse(''.join(outer['cells'][11]['source']))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'FROZEN_B64' for t in n.targets))
    data = base64.b64decode(ast.literal_eval(node.value), validate=True)
    assert sha(data) == FROZEN_SHA
    frozen = json.loads(data)
    known = set(dir(builtins)) | {'__name__'}
    sequence = (2, 5, 26, 28, 30, 32)
    rows = []
    for i in sequence:
        source = ''.join(frozen['cells'][i]['source'])
        compile(source, f'cell_{i}', 'exec')
        table = symtable.symtable(source, f'cell_{i}', 'exec')
        symbols = table.get_symbols()
        bound = {s.get_name() for s in symbols if s.is_assigned() or s.is_imported()}
        referenced = {s.get_name() for s in symbols if s.is_referenced()}
        unresolved = sorted(referenced - known - bound)
        assert not unresolved, (i, unresolved)
        rows.append(dict(cell=i, source_sha256=sha(source.encode()),
                         prior_global_dependencies=sorted(referenced & known - set(dir(builtins))),
                         unresolved_top_level_globals=unresolved))
        known |= bound
    source32 = ''.join(frozen['cells'][32]['source'])
    assignment = next(n for n in ast.parse(source32).body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'ENG_FILES' for t in n.targets))
    embedded = ast.literal_eval(assignment.value)
    for name, text in embedded.items():
        compile(text, name, 'exec')
    result = dict(status='PASS_STATIC_SOURCE_DEPENDENCIES', source_sha256=SOURCE_SHA,
                  frozen_sha256=FROZEN_SHA, minimum_sequence=list(sequence), cells=rows,
                  embedded_sources={name:sha(text.encode()) for name,text in embedded.items()},
                  required_runtime_adaptations=['Override COMP after26 before28',
                    'Allow only pinned benchmark path in28',
                    'Require IS_RERUN and unchanged COMP after30',
                    'Use exact pinned masked Engine2 computation patch32'],
                  limitations=['Static module globals only; no environment/asset/kernel execution',
                    'Nested functions depend on their documented public mounts and packages'],
                  notebook_executed=False, gpu_used=False, data_loaded=False)
    out = Path(__file__).with_suffix('.json')
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'], sequence=list(sequence), output=str(out))))


if __name__ == '__main__':
    main()
