"""Build the offline Exp64 notebook once the complete-bank receipts are verified."""

import ast
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from compare_layers import digest, read, seal

EXP19 = ROOT/'exp19/competition_candidate'
EXP53 = ROOT/'exp53/competition_candidate'
NAME = 'casmi26-exp64-native-frnet-ice-tail'


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'Expected exactly one template marker: {old!r}')
    return text.replace(old,new)


def embedded(source,name):
    names = [node for node in ast.parse(source).body if isinstance(node,ast.Assign)
             and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name]
    if len(names)!=1:
        raise ValueError(f'Missing pinned payload: {name}')
    return ast.literal_eval(names[0].value)


def package():
    combined = read(HERE/'verification.json')
    if any(digest(HERE/f)!=h for f,h in combined['code'].items()):
        raise ValueError('Combined production functions changed after replay verification')
    smoke_path = HERE/'visible_smoke.json'
    smoke = read(smoke_path)
    if (not smoke['successful_probe'] or not smoke['base_preserved']
            or smoke['notebook_votes_sha256']!=digest(HERE/'notebook_votes.py')):
        raise ValueError('The notebook FRNet adapter has no matching local smoke receipt')
    cli = read(EXP19/'compact/full_cli_parity.json')
    template = EXP19/'compact/full'
    meta = read(template/'kernel-metadata.json')
    notebook = template/meta['code_file']
    if digest(notebook)!=cli['notebook'] or combined['bank']!=cli['bank']:
        raise ValueError('Full compact bank or notebook differs from its CLI parity')
    baseline = ROOT/'baseline/kaggle_v1'
    original = read(baseline/read(baseline/'kernel-metadata.json')['code_file'])
    fr_kernel = EXP53/'kernel'
    fr_notebook = fr_kernel/read(fr_kernel/'kernel-metadata.json')['code_file']
    if digest(fr_notebook)!=read(EXP53/'package_freeze.json')['candidate_sha256']:
        raise ValueError('Pinned FRNet production notebook changed')
    fr_source = ''.join(read(fr_notebook)['cells'][-1]['source'])
    constants = dict(_EXP64_FRNET_COLLECT=(HERE/'frnet_vote.py').read_text(encoding='utf8'))
    frnet_assignments = dict(SOURCE='_FH_SCORING_SOURCE',METRIC='_FH_METRIC_SOURCE',
                             POLICY='_FH_POLICY_SOURCE',CONFIG='_FH_CONFIG')
    for n,assignment in frnet_assignments.items():
        constants['_EXP64_FRNET_'+n] = embedded(fr_source,assignment)
    prefix = ''.join(f'{n} = {v!r}\n' for n,v in constants.items())
    for n,v in constants.items():
        if isinstance(v,str):
            compile(v,n,'exec')
    nb = read(notebook)
    source = ''.join(nb['cells'][-1]['source'])
    modules = embedded(source,'_fresh_modules')
    first,_,rest = source.partition('\n')
    if not first.startswith('_fresh_modules = '):
        raise ValueError('Compact runner did not start with its module inventory')
    modules['merge_votes.py'] = (HERE/'merge_votes.py').read_text(encoding='utf8')
    modules['packed_entry.py'] = once(modules['packed_entry.py'],'from packed_overlay import apply_packed, load_bank',
                                      'from packed_overlay import load_bank\nfrom merge_votes import apply_with_private_votes as apply_packed')
    for name,module in modules.items():
        compile(module,name,'exec')
    source = '_fresh_modules = '+repr(modules)+'\n'+rest
    anchor = 'def _fresh_run(work, comp, rerun):'
    source = once(source,anchor,prefix+(HERE/'notebook_votes.py').read_text(encoding='utf8')+'\n\n'+anchor)
    insertion = '''        exp64_started = _fresh_now()
        exp64_votes, exp64_frnet = _exp64_collect_votes(work, query, local_base, rerun,
                                                      exp64_started + budget - 120.0, assets, stage)
        budget -= _fresh_now() - exp64_started
        if budget <= 120.0:
            raise TimeoutError('Insufficient combined overlay budget after FRNet')
        env['CASMI_EXP64_FRNET_VOTES'] = str(exp64_votes)
'''
    marker = "        args = [_fresh_sys.executable, '-B', str(stage / 'runtime.py'), '--query', str(query),"
    source = once(source,marker,insertion+marker)
    marker = "        if rerun and report['changed']:"
    source = once(source,marker,'''        if (report['native_frnet_votes'] != exp64_frnet['frnet_winners']
                or _fresh_digest(exp64_votes) != exp64_frnet['votes_sha256']):
            raise ValueError('FRNet and compact output receipts disagree')
        report['native_frnet'] = exp64_frnet
'''+marker)
    source = once(source,"'exp19_receipt.json'","'exp64_receipt.json'")
    compile(source,'exp64_kaggle_cell.py','exec')
    nb['cells'][-1].update(id='exp64-frnet-ice-tail',source=source)
    if len(original['cells'])!=41 or nb['cells'][:-1]!=original['cells']:
        raise ValueError('The 41 native .531 cells did not stay exact')
    meta.update(id='jarturo/'+NAME,title=NAME,code_file=NAME+'.ipynb',
                is_private=True,enable_internet=False)
    if any(s not in meta['dataset_sources'] for s in ('jarturo/casmi26-exp19-complete-parent-profiles',
            'taeyangg4/casmi26-fr3to25-clean','dmitriigluzdov/casmi26-natural-product-knowledge-table')):
        raise ValueError('Expected pinned compaction and FRNet assets')
    folder = HERE/'kernel'
    folder.mkdir(exist_ok=True)
    code = folder/meta['code_file']
    meta_path = folder/'kernel-metadata.json'
    seal(code,nb)
    seal(meta_path,meta)
    seal(HERE/'package_freeze.json',dict(notebook=digest(code),metadata=digest(meta_path),bank=cli['bank'],
                                         original_cells=41,combined_parity=digest(HERE/'verification.json'),
                                         compact_cli_parity=digest(EXP19/'compact/full_cli_parity.json'),
                                         local_notebook_smoke=digest(smoke_path),source_frnet_notebook=digest(fr_notebook),
                                         policy='frnet_ice_tail'))
    print(code,flush=True)


if __name__=='__main__':
    package()
