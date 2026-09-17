"""Pruebas de los nucleos numericos del pipeline (sin datos de la competencia).

Ejecutar:  python tests/test_kernels.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kaggle"))
import casmi26_retrieval as R  # noqa: E402


def csr(spectra):
    """[(mzs, intensidades), ...] -> (offsets, mz plano, intensidad plana)."""
    off = np.zeros(len(spectra) + 1, np.int64)
    for i, (m, _) in enumerate(spectra):
        off[i + 1] = off[i] + len(m)
    mz = np.concatenate([np.asarray(m, np.float32) for m, _ in spectra])
    it = np.concatenate([np.asarray(v, np.float32) for _, v in spectra])
    return off, mz, it


def test_neutral_mass():
    # cafeina, [M+H]+ = 195.0877 -> neutra 194.0804
    nm = R.neutral_mass(np.array([195.08765]), np.array(["[M+H]+"], dtype=object))
    assert abs(nm[0] - 194.08038) < 1e-3, nm
    # aducto desconocido -> NaN
    nm = R.neutral_mass(np.array([300.0]), np.array(["[M+Xx]+"], dtype=object))
    assert np.isnan(nm[0])
    # [2M+H]+ divide entre 2
    nm = R.neutral_mass(np.array([389.16]), np.array(["[2M+H]+"], dtype=object))
    assert 193.0 < nm[0] < 195.0, nm
    print("ok  neutral_mass")


def test_clean_and_sim():
    a = ([100.0, 150.0, 200.0, 201.0], [1.0, 0.5, 0.001, 0.25])
    b = ([100.0, 150.0, 300.0], [1.0, 0.5, 0.8])
    off, mz, it = csr([a, b])
    new_off, cmz, cw = R.clean_library(off, mz, it, R.CFG.INT_FLOOR, R.CFG.MAX_PEAKS,
                                       R.CFG.INT_POWER, R.CFG.ENT_WEIGHT)
    # el pico de 0.001 (0.1% del pico base) cae por el piso de intensidad
    assert new_off[1] - new_off[0] == 3, new_off
    # los picos quedan ordenados por m/z y los pesos suman 1
    s0 = slice(new_off[0], new_off[1])
    assert np.all(np.diff(cmz[s0]) > 0)
    assert abs(cw[s0].sum() - 1.0) < 1e-5

    # un espectro consigo mismo -> similitud 1
    x_mz, x_w = cmz[s0], cw[s0]
    assert abs(R.entropy_sim(x_mz, x_w, x_mz, x_w, R.CFG.MZ_TOL) - 1.0) < 1e-5
    # espectros distintos -> menor
    s1 = slice(new_off[1], new_off[2])
    sim_ab = R.entropy_sim(x_mz, x_w, cmz[s1], cw[s1], R.CFG.MZ_TOL)
    assert 0.0 <= sim_ab < 1.0, sim_ab
    print(f"ok  clean_library / entropy_sim (sim distinta = {sim_ab:.3f})")


def test_shifted_sim():
    """Un analogo desplazado 14 Da (un CH2 de diferencia) debe puntuar alto."""
    q_mz = np.array([100.0, 150.0, 200.0], np.float32)
    q_w = np.array([0.5, 0.3, 0.2], np.float32)
    shift = 14.0157
    lib_mz = (q_mz - shift).astype(np.float32)
    direct = R.entropy_sim(q_mz, q_w, lib_mz, q_w, R.CFG.MZ_TOL)
    shifted = R._shifted_sim(q_mz, q_w, lib_mz, q_w, R.CFG.MZ_TOL, shift)
    assert shifted > 0.99, shifted
    assert shifted > direct, (shifted, direct)
    print(f"ok  _shifted_sim (directa {direct:.3f} -> desplazada {shifted:.3f})")


def test_search_window():
    spectra = [([100.0, 200.0], [1.0, 0.5]),
               ([100.0, 200.0], [1.0, 0.5]),
               ([111.0, 222.0], [1.0, 0.5])]
    off, mz, it = csr(spectra)
    new_off, cmz, cw = R.clean_library(off, mz, it, R.CFG.INT_FLOOR, R.CFG.MAX_PEAKS,
                                       R.CFG.INT_POWER, R.CFG.ENT_WEIGHT)
    q_mz = cmz[new_off[0]:new_off[1]]
    q_w = cw[new_off[0]:new_off[1]]
    sims = R.search_window(q_mz, q_w, 0, 3, new_off, cmz, cw, R.CFG.MZ_TOL)
    assert sims[0] > 0.99 and sims[1] > 0.99 and sims[2] < sims[0], sims

    lib_mass = np.array([300.0, 300.0, 314.0157])
    sims2 = R.search_shifted(q_mz, q_w, 0, 3, new_off, cmz, cw, R.CFG.MZ_TOL,
                             lib_mass, 300.0)
    assert sims2[0] > 0.99, sims2
    print(f"ok  search_window / search_shifted ({np.round(sims, 3)})")


def test_merge_peaks():
    mzs = np.array([100.0, 100.004, 150.0, 300.0], np.float32)
    ws = np.array([0.2, 0.5, 0.3, 0.1], np.float32)
    m, w = R.merge_peaks(mzs, ws, R.CFG.MZ_TOL)
    assert len(m) == 3, m           # los dos picos a <0.01 Da se colapsan
    assert abs(w.sum() - 1.0) < 1e-6
    assert abs(m[0] - 100.004) < 1e-3  # se queda el mas intenso
    print("ok  merge_peaks")


if __name__ == "__main__":
    test_neutral_mass()
    test_clean_and_sim()
    test_shifted_sim()
    test_search_window()
    test_merge_peaks()
    print("\ntodas las pruebas pasaron")
