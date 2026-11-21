"""Match acquisition settings at training and prediction, with an explicit unknown condition."""
import re
import numpy as np

from features import ADDUCTS


def energy_values(ev, original, units):
    if units != "eV":
        return ()
    normalized = tuple(sorted(abs(float(x)) for x in ev if np.isfinite(x))) if ev is not None else ()
    raw = str(original or "").strip()
    parsed = ()
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)*", raw):
        parsed = tuple(sorted(abs(float(x)) for x in raw.split(",")))
    if normalized and parsed and normalized != parsed:
        return ()
    return normalized or parsed


def setting(adduct, energies):
    return adduct + "|" + ",".join(format(v, "g") for v in energies)


def condition_vector(name):
    adduct, values = name.split("|")
    e = np.array([float(s) for s in values.split(",")])
    onehot = np.zeros(len(ADDUCTS), np.float32)
    onehot[ADDUCTS.index(adduct)] = 1.
    return np.r_[onehot, float(adduct.endswith("-")), e.min()/100., e.mean()/100., e.max()/100.,
                 e.std()/100., min(5, len(e))/5.].astype(np.float32)
