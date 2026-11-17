"""Strict RDKit default molecular-formula parser; unknown syntax is never excluded."""
import re
from rdkit import Chem

ELEMENTS={Chem.GetPeriodicTable().GetElementSymbol(z):z for z in range(1,119)}
ELEMENT=re.compile(r'([A-Z][a-z]?)([1-9][0-9]*)?')
CHARGE=re.compile(r'[+-](?:[1-9][0-9]*)?\Z')

def signature(formula):
    if not formula:return None
    end=CHARGE.search(formula)
    if end:formula=formula[:end.start()]
    if not formula:return None
    counts={};pos=0;seen=set()
    for match in ELEMENT.finditer(formula):
        if match.start()!=pos:return None
        pos=match.end();symbol=match[1]
        if symbol not in ELEMENTS or symbol in seen:return None
        seen.add(symbol)
        z=ELEMENTS[symbol];count=int(match[2]) if match[2] else 1
        if z!=1:counts[z]=counts.get(z,0)+count
    if pos!=len(formula):return None
    return tuple(sorted(counts.items()))

def classify(raw64,target_signatures):
    assert len(raw64)==64
    zero=raw64.find(b'\0')
    if zero<0:return 8,None
    if any(raw64[zero:]):return 16,None
    text=raw64[:zero]
    if not text:return 2,None
    try:formula=text.decode('ascii')
    except UnicodeDecodeError:return 32,None
    sig=signature(formula)
    if sig is None:return 4,None
    return (1 if sig in target_signatures else 0),sig

def self_checks():
    assert signature('C6H6O2')==signature('C6H5O2-')==((6,6),(8,2))
    assert signature('Fe2+')==((26,2),)
    assert signature('Fe+2')==((26,1),)
    assert signature('HeHfHgHoHs')==tuple(sorted((ELEMENTS[s],1) for s in ('He','Hf','Hg','Ho','Hs')))
    assert signature('H2')==()
    for invalid in ('','H0','C01','C.2H2O','C(OH)2','[13C]H4','D2O','T','C+0','C++','Xx2','C 2','C1-2junk','CCH4','HH','Fe+2\n'):
        assert signature(invalid) is None,invalid
    assert classify(b'C'*64,set())[0]==8
    assert classify(b'\0'*64,set())[0]==2
    assert classify(b'C\0H'+b'\0'*61,set())[0]==16
    assert classify(b'\xff'+b'\0'*63,set())[0]==32
    assert classify(b'[13C]H4'+b'\0'*57,set())[0]==4
    assert classify(b'C2H6O'+b'\0'*59,{((6,2),(8,1))})[0]==1
    return {'element_symbols_not_H_substrings':True,'charge_suffix_sign_before_count':True,
            'whole_formula_consumed':True,'all_unknown_classes_retained':True}
