"""Clave unica de la metrica de CASMI 2026 y MRR@25.

Clave: SMILES -> quitar estereoquimica -> tautomero canonico (RDKit 2026.03.3) -> InChIKey14.
Usarla para deduplicar pools y listas y para evaluar. Ver docs/VALIDATION.md, seccion 1.
"""
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_enumerator = None


def _canon():
    global _enumerator
    if _enumerator is None:
        _enumerator = rdMolStandardize.TautomerEnumerator()
    return _enumerator


def plain_key(smiles, keep_stereo=False):
    """InChIKey14 sin canonicalizar tautomeros (para comparar)."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    if not keep_stereo:
        Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


def metric_key(smiles, keep_stereo=False):
    """Clave de la metrica; None si RDKit no puede leer o canonicalizar el SMILES."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    if not keep_stereo:
        Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(_canon().Canonicalize(m))[:14] or None
    except Exception:
        return None


def metric_smiles(smiles):
    """SMILES de salida para un envio: sin estereo, tautomero canonico."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToSmiles(_canon().Canonicalize(m))
    except Exception:
        return None


def metric_keys_chunk(smiles_list):
    """Para ProcessPoolExecutor: devuelve [(plain_key, metric_key)] en el mismo orden."""
    return [(plain_key(s), metric_key(s)) for s in smiles_list]


def reciprocal_rank(candidate_keys, true_key, k=25):
    """1/rango del primer acierto entre los primeros k candidatos no vacios; 0 si no esta.

    Como el scorer v13: las entradas vacias se descartan antes de asignar rangos y un
    candidato ilegible (clave None) solo consume un puesto.
    """
    for rank, key in enumerate(candidate_keys[:k], 1):
        if key is not None and key == true_key:
            return 1.0 / rank
    return 0.0
