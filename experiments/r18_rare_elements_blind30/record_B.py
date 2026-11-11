"""Second pass: frozen learned rankings visible; identities still sealed."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8'))
assert not (HERE/'draft_B.json').exists() and not (HERE/'unblind_event.json').exists()
assert hashlib.sha256((HERE/'predictions_A.json').read_bytes()).hexdigest()==read('freeze_A.json')['predictions_sha256']
A=read('predictions_A.json')
choices={
'E01':('C01 C02','Mantengo C01 frente a la unanimidad del modelo por C02. El ion I− y los fragmentos que lo acompañan contradicen una estructura sin I; el voto no sustituye la evidencia elemental.'),
'E02':('C02 C01','Mantengo C02: dos semillas coinciden con la evidencia de fenilos y productos fosforados; la tercera no aporta una explicación de los picos.'),
'E03':('C02 C01','Mantengo C02: dos semillas respaldan la conectividad favorecida por las vistas protonadas; el empate de la vista sodiada persiste.'),
'E04':('C01 C08 C15 C19 C03 C17','Cambio provisionalmente a C01, primero en dos semillas y segundo en la tercera. La amida dipropilada puede dar productos nitrogenados alifáticos, pero no queda resuelta la retención de NH4 ni el error de masa cercano al límite. Continúan confianza baja y abstención.'),
'E05':('C27 C24 C22 C38 C21','Mantengo C27: unanimidad de las semillas y evidencia PS+/fragmentos fosforados. Reordeno solo alternativas lejanas.'),
'E06':('C03 C02 C04 C01','Mantengo C03, apoyado por dos semillas y por la serie organofosforada; la primaria elige C02 pese a un precursor peor y escasa evidencia.'),
'E07':('C02 C01','Mantengo C02. Dos modelos coinciden; el ion yoduro sigue siendo el argumento principal frente al candidato bromado.'),
'E08':('C03 C02 C01','Cambio el orden provisional a C03 por unanimidad de las semillas, pero ningún candidato explica los productos intensos. Mantengo sospecha de precursor redondeado y abstención; el voto no valida el conjunto.'),
'E09':('C02 C01 C03 C04','Mantengo C02: los tres modelos coinciden con pérdida de fosfato, cabeza polar y resto esteroidal.'),
'E10':('C01 C08','Mantengo C01 aunque las tres semillas prefieren C08. Los productos complementarios a baja energía, el ajuste de precursor y el pequeño M+2 favorecen C01; no sigo un empate de cobertura por dos cortes.'),
'E11':('C02 C01','Mantengo C02 frente a dos semillas por C01: las dos vistas apoyan la pérdida 74.037 y los productos 304/305.'),
'E12':('C01 C02','Mantengo C01 como desempate débil, ahora apoyado por los tres modelos. La información sigue dominada por el triphosfato común; no incremento confianza ni retiro abstención.'),
'E13':('C02 C05 C01 C06 C03','Mantengo C02 pese al bajo rango en los modelos: la serie exacta de siloxanos en qToF ofrece una explicación coherente que los otros candidatos no tienen. El desacuerdo de masas entre instrumentos conserva la confianza media.'),
'E14':('C02 C01 C17 C04','Mantengo C02 aunque las tres semillas ponen primero C01. La masa del precursor y la pérdida H3PO4 separan lo que el ion bencilo no puede distinguir.'),
'E15':('C13 C02 C05 C01 C12','Mantengo C13 frente al consenso parcial por C05: la secuencia pérdida de fosfato, pérdida de triazol y fragmentos difluorados es más coherente.'),
'E16':('C01 C02','Mantengo C01, unanimidad de los modelos y fragmentos aminoalifáticos complementarios.'),
'E17':('C01 C03 C02 C04','Mantengo C01, primero en las tres semillas. El apoyo refuerza la preferencia sin resolver de manera experimental las rutas de los fragmentos intensos; confianza media.'),
'E18':('C02 C01 C03','Mantengo C02, unanimidad y señales de piperidina/hidrazida consistentes entre instrumentos.'),
'E19':('C02 C03 C01','Mantengo C02, unanimidad y pérdida de isopropilamina compatible con el resto de la estructura.'),
'E20':('C01 C02','Mantengo C01, unanimidad y repetición de productos aromáticos carbonilados en ambas vistas.'),
'E21':('C01 C02','Mantengo C01, unanimidad y pérdida de etilamina. No transforma el único ejemplo de Se en una estimación de generalización.'),
'E22':('C02 C07 C05 C04 C06','Mantengo C02 pese a que los modelos prefieren moléculas bromadas. La vista negativa aporta I− inequívoco y la positiva separa los dos candidatos yodados.'),
'E23':('C03 C21 C04','Mantengo C03: dos semillas coinciden y las vistas negativas aportan señales de P que C21 no explica. El empate de la vista positiva no basta para cambiar.'),
'E24':('C03 C01 C07 C06 C02','Cambio provisionalmente a C03, primero en dos semillas y segundo en la otra. La primera decisión tenía apoyo parcial y ningún candidato resuelve bien los productos complementarios; mantengo abstención y confianza baja.'),
'E25':('C18 C24 C05 C08','Mantengo C18, primero en una semilla, aunque las otras lo infravaloran. Varios productos exactos de Si y las diferencias entre ellos pesan más que la cobertura permisiva de los candidatos sin Si.'),
'E26':('C01 C02 C03','Mantengo C01, apoyado por dos modelos; los productos pesados que retienen I son más específicos que el 76 compartido.'),
'E27':('C06 C08 C07 C13 C04','Mantengo C06 como orden forzado de baja confianza: una semilla coincide. Las otras prefieren C08 sin S, pero las composiciones de 97.0105/99.0262/44.9794 no quedan explicadas. Ninguna opción está bien establecida.'),
'E28':('C02 C01','Mantengo C02: unanimidad y conservación elemental compatible con expulsión de la parte fosforada.'),
'E29':('C10 C03 C09 C04 C08','Mantengo C10: las semillas no lo ponen primero pero la combinación trimetilsililo/pérdida de CO2/precursor ofrece evidencia específica. No tomo un ion 73 aislado como prueba suficiente.'),
'E30':('C02 C17 C06 C08','Mantengo C02, primero en una semilla. BO2− y varios fragmentos que retienen B respaldan C02; el consenso parcial por C17 no explica esas señales con la misma precisión.')}
cases={c['case_id']:c for c in read('phase_A_cases.json')}
assert set(choices)==set(cases)
out=[]
for a in A:
    cid=a['case_id'];pref,reason=choices[cid];pref=pref.split();ids={m['candidate_id'] for m in cases[cid]['candidates']}
    assert len(pref)==len(set(pref)) and set(pref)<=ids
    tail=[x for x in a['ranking'] if x not in pref]
    remaining=[m for m in cases[cid]['candidates'] if m['candidate_id'] not in pref+tail]
    def score(m):return sum(v['one_cut_intensity']+.6*v['two_cut_extra'] for v in m['chemical_evidence'])/len(m['chemical_evidence'])
    tail += [m['candidate_id'] for m in sorted(remaining,key=lambda m:(-score(m),m['candidate_id']))]
    rank=(pref+tail)[:min(25,len(ids))]
    out.append(dict(case_id=cid,ranking=rank,confidence=a['confidence'],would_abstain_from_exact_identity=a['would_abstain_from_exact_identity'],phase_A_top1=a['ranking'][0],top1_changed=rank[0]!=a['ranking'][0],manually_ordered_prefix=pref,reason=reason,tail_rule='Phase A order after revised prefix; additional positions use the same untrained chemical coverage.'))
(HERE/'draft_B.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(recorded=len(out),top1_changes=sum(r['top1_changed'] for r in out),labels_read=False)))
