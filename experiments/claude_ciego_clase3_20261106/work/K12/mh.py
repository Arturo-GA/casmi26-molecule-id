"""Wrapper: run casetools subcommands with the K12 packet re-labelled as [M+H]+ (hypothesis that
the declared [M+NH4]+ is a mis-annotation; same ion formula C13H24N3O2+).
Usage: python -I mh.py <subcommand> K12 [options]"""
import sys, json, copy
from pathlib import Path
TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(TOOLS))
import casetools as ct
_orig = ct.load
ADDUCT = '[M+H]+'
def load(case):
    pk = copy.deepcopy(_orig(case))
    for s in pk['spectra']:
        s['adduct'] = ADDUCT
    return pk
ct.load = load
if __name__ == '__main__':
    sys.argv = ['casetools.py'] + sys.argv[1:]
    ct.main()
