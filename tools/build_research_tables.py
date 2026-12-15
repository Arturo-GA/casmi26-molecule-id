"""Genera las tablas de docs/research/tablas/ a partir de fórmulas.

Las masas no se escriben a mano: se calculan desde la composición elemental con
masas monoisotópicas, para que no haya errores de transcripción. Solo usa la
biblioteca estándar.

    python tools/build_research_tables.py
"""
import csv
import os
import re

# Masas monoisotópicas del isótopo más abundante (Da).
MASS = {
    "H": 1.00782503223,
    "C": 12.0,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Br": 78.9183376,
}
ELECTRON = 0.000548579909

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "research", "tablas")

_TOKEN = re.compile(r"([A-Z][a-z]?)(-?\d*)")


def parse(formula):
    """'C6H10O5' -> {'C': 6, 'H': 10, 'O': 5}. Admite subíndices negativos (H-2)."""
    comp = {}
    for elem, count in _TOKEN.findall(formula):
        comp[elem] = comp.get(elem, 0) + (int(count) if count not in ("", "-") else 1)
    return comp


def mass(formula):
    return sum(MASS[e] * n for e, n in parse(formula).items())


def ion_mz(formula, charge):
    """m/z de un ion de carga `charge` (con signo) y composición `formula`."""
    return (mass(formula) - charge * ELECTRON) / abs(charge)


# --- Aductos -----------------------------------------------------------------
# (nombre, modo, n_M, carga, composición que se suma a n·M, en el test, nota)
ADDUCTS = [
    ("[M+H]+", "pos", 1, 1, "H", True, ""),
    ("[M+NH4]+", "pos", 1, 1, "NH4", True, ""),
    ("[M+Na]+", "pos", 1, 1, "Na", True, "fragmenta poco; espectros pobres"),
    ("[M+K]+", "pos", 1, 1, "K", True, "fragmenta poco; espectros pobres"),
    ("[M-H2O+H]+", "pos", 1, 1, "H-1O-1", True, "fragmento en fuente: el espectro es el del ion [M+H-H2O]+"),
    ("[M-2H2O+H]+", "pos", 1, 1, "H-3O-2", True, "en enveda-180 aparece como [M-H4O2+H]+"),
    ("[M-H]-", "neg", 1, -1, "H-1", True, ""),
    ("[M-H2O-H]-", "neg", 1, -1, "H-3O-1", True, "fragmento en fuente"),
    ("[M+CH2O2-H]-", "neg", 1, -1, "CHO2", True, "formiato; etiqueta frecuentemente mal puesta en GNPS/MassBank"),
    ("[M+Cl]-", "neg", 1, -1, "Cl", True, ""),
    ("[M]+", "pos", 1, 1, "", False, "catión nativo (sales de amonio cuaternario, etc.)"),
    ("[2M+H]+", "pos", 2, 1, "H", False, "dímero: 13 % de train, ausente del test visible"),
    ("[2M+Na]+", "pos", 2, 1, "Na", False, "dímero"),
    ("[2M-H]-", "neg", 2, -1, "H-1", False, "dímero"),
    ("[M+C2H4O2-H]-", "neg", 1, -1, "C2H3O2", False, "acetato ([M+Hac-H]-)"),
    ("[M+Br]-", "neg", 1, -1, "Br", False, ""),
]

# --- Pérdidas neutras --------------------------------------------------------
# (nombre, fórmula, grupo, qué sugiere)
LOSSES = [
    ("H2", "H2", "pequeña", "deshidrogenación; poco específica"),
    ("CH3 (radical)", "CH3", "radical", "metoxilo aromático (flavonoides metilados); viola la regla del electrón par"),
    ("CH4", "CH4", "pequeña", "metoxilo/metilo; poco específica"),
    ("NH3", "NH3", "pequeña", "amina primaria, amida"),
    ("H2O", "H2O", "pequeña", "hidroxilo alifático, ácido; muy frecuente y poco específica"),
    ("HCN", "CHN", "pequeña", "nitrilo, heterociclo nitrogenado"),
    ("CO", "CO", "pequeña", "carbonilo, fenol, lactona; contracción de anillo"),
    ("C2H4", "C2H4", "pequeña", "etilo, etoxi; isobárica nominal con CO (dif. 0.036 Da)"),
    ("CH2O", "CH2O", "pequeña", "metoxilo, hidroximetilo"),
    ("CH3OH", "CH4O", "pequeña", "éster metílico, metoxilo"),
    ("H2S", "H2S", "pequeña", "tiol"),
    ("HCl", "HCl", "pequeña", "cloruro alifático"),
    ("C2H2O (ceteno)", "C2H2O", "acilo", "acetilo (O- o N-acetilo)"),
    ("C3H6", "C3H6", "pequeña", "isopropilo, propilo; isobárica nominal con ceteno (dif. 0.036 Da)"),
    ("CO2", "CO2", "pequeña", "ácido carboxílico (típica en modo negativo), lactona"),
    ("HCOOH", "CH2O2", "pequeña", "ácido carboxílico (H2O + CO); también el aducto formiato en negativo"),
    ("C2H5OH", "C2H6O", "pequeña", "éster etílico; isobárica nominal con HCOOH (dif. 0.036 Da)"),
    ("NO2", "NO2", "radical", "nitro"),
    ("C4H8", "C4H8", "pequeña", "prenilo (ruptura parcial), tert-butilo"),
    ("N(CH3)3", "C3H9N", "pequeña", "trimetilamonio (betaínas, colinas)"),
    ("CH3COOH", "C2H4O2", "acilo", "acetato (éster de acetilo)"),
    ("SO2", "SO2", "pequeña", "sulfona, sulfonamida"),
    ("C5H8 (isopreno)", "C5H8", "pequeña", "prenilo"),
    ("SO3", "SO3", "conjugado", "sulfato; isobárica nominal con HPO3 (dif. 0.0095 Da)"),
    ("HPO3", "HPO3", "conjugado", "fosfato"),
    ("C3H2O3 (malonilo)", "C3H2O3", "acilo", "malonil-glicósido"),
    ("C3H6O3", "C3H6O3", "azúcar", "ruptura cruzada del anillo de un C-glicósido (0,3X)"),
    ("H3PO4", "H3PO4", "conjugado", "fosfato"),
    ("C4H8O4", "C4H8O4", "azúcar", "ruptura cruzada del anillo de un C-hexósido (0,2X): firma de C-glicósido"),
    ("pentosa (residuo)", "C5H8O4", "azúcar", "O-pentósido (xilosa, arabinosa)"),
    ("desoxihexosa (residuo)", "C6H10O4", "azúcar", "O-ramnósido; isobárica nominal con cumaroilo (dif. 0.021 Da)"),
    ("cumaroilo (residuo)", "C9H6O2", "acilo", "éster de ácido p-cumárico"),
    ("galoilo (residuo)", "C7H4O4", "acilo", "galato (taninos, catequinas galoiladas)"),
    ("cafeoilo (residuo)", "C9H6O3", "acilo", "éster de ácido cafeico; isobárica nominal con hexosa (dif. 0.021 Da)"),
    ("hexosa (residuo)", "C6H10O5", "azúcar", "O-hexósido (glucosa, galactosa): la pérdida más informativa en productos naturales"),
    ("ácido hexurónico (residuo)", "C6H8O6", "azúcar", "glucurónido; isobárica nominal con feruloilo (dif. 0.015 Da)"),
    ("feruloilo (residuo)", "C10H8O3", "acilo", "éster de ácido ferúlico"),
    ("hexosa (con agua)", "C6H12O6", "azúcar", "hexosa perdida completa"),
]

# --- Diferencias de masa entre análogos (ΔM = consulta − librería) --------------
# Valen con ambos signos. (nombre, fórmula de la diferencia, explicación, origen)
DELTAS = [
    ("NH <-> O", "H-1N-1O", "desamidación / amida <-> ácido", "ejemplo de Cooper 2019 (NIST)"),
    ("H2", "H2", "doble enlace o anillo de más o de menos", "la más frecuente en la librería de sospechosos (Bittremieux 2023)"),
    ("O - H2", "H-2O", "oxidación de CH2 a C=O", "transformación común"),
    ("CH2", "CH2", "(des)metilación, homólogo", "top 3 en Bittremieux 2023"),
    ("O", "O", "(des)hidroxilación, oxidación", "top 5 en Bittremieux 2023"),
    ("H2O", "H2O", "ganancia/pérdida de agua", "top 4 en Bittremieux 2023"),
    ("CO", "CO", "carbonilación", "transformación común"),
    ("C2H4", "C2H4", "dos metilos o un etilo", "top 2 en Bittremieux 2023"),
    ("CH2O", "CH2O", "metoxilo en lugar de hidrógeno", "transformación común"),
    ("C2H2O", "C2H2O", "acetilación", "transformación común"),
    ("CO2", "CO2", "carboxilación", "transformación común"),
    ("C5H8", "C5H8", "prenilación", "frecuente en productos naturales"),
    ("SO3", "SO3", "sulfatación", "Bittremieux 2023 (-79.957)"),
    ("HPO3", "HPO3", "fosforilación", "Bittremieux 2023 (-79.966)"),
    ("C3H2O3", "C3H2O3", "malonilación", "frecuente en glicósidos de plantas"),
    ("C5H8O4", "C5H8O4", "pentosa", "glicosilación"),
    ("C6H10O4", "C6H10O4", "desoxihexosa (ramnosa)", "glicosilación"),
    ("C9H6O2", "C9H6O2", "cumaroilo", "acilación con ácidos hidroxicinámicos"),
    ("C7H4O4", "C7H4O4", "galoilo", "acilación"),
    ("C9H6O3", "C9H6O3", "cafeoilo", "acilación con ácidos hidroxicinámicos"),
    ("C6H10O5", "C6H10O5", "hexosa", "glicosilación; ejemplo de Cooper 2019 (saponarina)"),
    ("C6H8O6", "C6H8O6", "ácido hexurónico", "glucuronidación"),
    ("C10H8O3", "C10H8O3", "feruloilo", "acilación con ácidos hidroxicinámicos"),
]

# --- Iones diagnóstico -------------------------------------------------------
# (nombre, fórmula del ion, carga, qué sugiere). Lista corta de partida.
DIAGNOSTIC = [
    ("C3H5+", "C3H5", 1, "cadena alifática (calibrante de Enveda-180)"),
    ("C4H9+", "C4H9", 1, "cadena alifática"),
    ("C4H5O+", "C4H5O", 1, "fragmento de azúcar / furano"),
    ("C6H5+ (fenilo)", "C6H5", 1, "anillo bencénico"),
    ("C4H5O2+", "C4H5O2", 1, "fragmento de hexosa"),
    ("C7H7+ (tropilio)", "C7H7", 1, "bencilo"),
    ("C5H5O2+", "C5H5O2", 1, "fragmento de hexosa"),
    ("C5H14NO+ (colina)", "C5H14NO", 1, "colina, fosfocolinas"),
    ("C7H5O+ (benzoilo)", "C7H5O", 1, "benzoato, cetona aromática"),
    ("C6H7O3+", "C6H7O3", 1, "hexosa - 2 H2O (ion oxonio)"),
    ("C6H9O4+", "C6H9O4", 1, "hexosa - H2O (ion oxonio)"),
    ("C7H5O4+ (1,3A+)", "C7H5O4", 1, "anillo A 5,7-dihidroxilado de flavonoide (retro-Diels-Alder)"),
    ("C9H7O3+ (cafeoilo)", "C9H7O3", 1, "éster de ácido cafeico; a 0.021 Da del oxonio de hexosa"),
    ("C6H11O5+", "C6H11O5", 1, "hexosa (ion oxonio)"),
    ("C5H15NO4P+ (fosfocolina)", "C5H15NO4P", 1, "fosfatidilcolinas, esfingomielinas"),
    ("PO3-", "PO3", -1, "fosfato"),
    ("SO3-. (radical)", "SO3", -1, "sulfato"),
    ("HSO4-", "HSO4", -1, "sulfato"),
    ("H2PO4-", "H2PO4", -1, "fosfato; a 0.0095 Da de HSO4-"),
    ("C7H3O4- (1,3A-)", "C7H3O4", -1, "anillo A 5,7-dihidroxilado de flavonoide (retro-Diels-Alder)"),
]


def write(name, header, rows):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{name}: {len(rows)} filas")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    for name, mode, n_m, charge, comp, in_test, note in ADDUCTS:
        shift = mass(comp) - charge * ELECTRON
        rows.append([name, mode, n_m, charge, f"{shift:.6f}", "si" if in_test else "no", note])
    write(
        "aductos.csv",
        ["aducto", "modo", "n_M", "carga", "desplazamiento_da", "en_test", "nota"],
        rows,
    )

    rows = sorted(([n, f, f"{mass(f):.6f}", g, s] for n, f, g, s in LOSSES), key=lambda r: float(r[2]))
    write("perdidas_neutras.csv", ["perdida", "formula", "masa_da", "grupo", "sugiere"], rows)

    rows = sorted(([n, f, f"{mass(f):.6f}", e, o] for n, f, e, o in DELTAS), key=lambda r: float(r[2]))
    write("delta_masas.csv", ["delta", "formula", "masa_da", "explicacion", "origen"], rows)

    rows = sorted(
        ([n, f, c, f"{ion_mz(f, c):.6f}", s] for n, f, c, s in DIAGNOSTIC),
        key=lambda r: (-r[2], float(r[3])),
    )
    write("iones_diagnostico.csv", ["ion", "formula", "carga", "mz", "sugiere"], rows)


if __name__ == "__main__":
    main()
