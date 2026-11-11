"""Exact archived numpy functions without importing optional table/chemistry packages."""
import ast
import numpy as np
from common65 import R35,R37

def extract(path,names):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns

window=extract(R35/'retrieval.py',{'window'})['window']
def public_functions():
    ns=extract(R37/'core.py',{'model_ranks','fuse','metric'})
    return ns['fuse'],ns['metric']
