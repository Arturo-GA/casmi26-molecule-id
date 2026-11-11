"""Second manual pass, model rankings available, answers still sealed."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
assert not (HERE/'draft_B.json').exists()
assert not (HERE/'unblind_event.json').exists()
f=read(HERE/'freeze_A.json')
assert hashlib.sha256((HERE/'predictions_A.json').read_bytes()).hexdigest()==f['predictions_sha256']
A=read(HERE/'predictions_A.json')
cases={c['case_id']:c for c in read(HERE/'phase_A_cases.json')}
choices={
'B21':('C08 C03 C12 C06 C10 C05','Mantengo C08 por la evolución 210 -> 154 y sus unidades oxigenadas, con confianza media. Las semillas discrepan entre C06/C12/C03; el apoyo a bromados no aporta una explicación química única. C03/C12 pasan por delante de C05 como alternativas, sin ocultar el problema de masa exacta/aducto.'),
'B22':('C03 C04 C01 C05 C02','Mantengo el par indólico C03/C04 aunque dos semillas prefieren C01. El producto dominante 130.065 y su posible pérdida de HCN siguen siendo más específicos que el voto. No se resuelve la posición del doble enlace terpénico.'),
'B23':('C01 C03 C04 C02','Cambio a C01, primero en dos semillas y segundo candidato relevante en la restante. Mi prioridad C03 tenía apoyo químico mínimo. Es un desempate asistido de baja confianza; los picos anómalos continúan sin explicación y mantengo la abstención.'),
'B24':('C01 C08 C03 C06 C14 C15','Mantengo C01 aunque las semillas priorizan otras estructuras. La pérdida común de C4H8O en ambas polaridades y la posterior pérdida de HF son más específicas que el orden del modelo. C08/C03/C06 suben entre alternativas, sin reemplazar esa evidencia.'),
'B25':('C15 C22 C19 C12 C24 C01','Mantengo C15 por la pareja fragmento/pérdida 209.098/170.073. Solo una semilla lo sitúa primero; el consenso parcial en sulfonamidas no explica tan directamente la escisión bisfenólica. C22/C19 quedan como alternativas asistidas.'),
'B26':('C03 C02 C01 C04','Mantengo C03, preferido por dos semillas. Las masas de varios productos y el balance de oxígeno justifican la elección incluso frente a la tercera semilla. Ajusto solo el orden de alternativas según el apoyo de los modelos.'),
'B27':('C05 C03 C02 C04','Mantengo C05 por fórmulas nitrogenadas con errores sub-mDa y las mitades complementarias; una semilla coincide y otra lo sitúa segundo. No sigo a C03 por su mayor cobertura permisiva, ni a la sulfonamida C02 de la primaria.'),
'B28':('C08 C10 C14 C04','Mantengo C08: las tres semillas coinciden con la evidencia del fosfato y la pérdida alquílica a baja energía. C10 sube segundo por el apoyo consistente del modelo, conservando C14 como alternativa de masa cercana.'),
'B29':('C03 C05 C06 C07 C08','Mantengo C03 delante de C05: ambos tienen apoyo y C03 está entre los tres primeros de cada semilla. Esto no constituye una prueba de posición de los cloros; la confianza en identidad sigue baja.'),
'B30':('C01 C05 C08 C02 C07 C04','Mantengo C01 por la pérdida de 294.095 y la pareja 197/179, aunque ninguna semilla lo pone primero. Los líderes aromáticos no sustituyen la evidencia de la pareja de azúcares. Continúa la objeción por interferencias en varias vistas.'),
'B31':('C09 C02 C10 C15 C14 C19','Cambio el desempate de las tres amidas a C09, primero en dos semillas y tercero en la otra. C02/C10 conservan las siguientes posiciones. No apareció una señal química que identifique el anillo de forma única; sigue siendo baja confianza.'),
'B32':('C05 C01 C03 C04 C02','Mantengo C05: las tres semillas coinciden y el conjunto de pérdidas HNO2/H2SO4 y productos de azufre lo respalda. Solo cambia el orden de alternativas lejanas.'),
'B33':('C11 C12 C07 C08 C01','Cambio el desempate a C11: dos semillas lo ponen primero y la restante segundo. Los cuatro candidatos principales mantienen los mismos grupos apoyados por los espectros. No atribuyo al modelo una resolución demostrada de la posición de los halógenos.'),
'B34':('C14 C13 C03 C15 C06 C17 C19','Cambio a C14 por unanimidad de las tres semillas, dado que mi prioridad C13 no tenía una trayectoria convincente. Sigue siendo un caso de abstención: el aducto amonio y las masas incoherentes no están resueltos. No presento el voto como explicación química.'),
'B35':('C17 C06 C29 C19 C09','Cambio a C17, primero en las tres semillas, con C06 segundo también en las tres. Ambos permiten la unidad bromada que da 226 y la unidad heterocíclica que da 110/82. La secuencia de pérdida de C2H4 no era exclusiva de C19/C29; ese fue el límite de mi elección inicial. La decisión continúa siendo de baja confianza.'),
'B36':('C06 C19 C18 C15 C02 C20 C09 C11','Mantengo provisionalmente C06, líder de dos semillas y tercero en la restante. C19/C18/C15 suben como alternativas asistidas. La concordancia parcial no corrige los defectos del espectro; mantengo abstención de identidad.'),
'B37':('C29 C06 C07 C32 C25','Cambio el desempate a C29, primero en dos semillas y segundo en la otra. Mi preferencia por deshidratación de alcoholes en C06 era débil y la masa de ambas mitades es compartida. La asistencia ordena dos alternativas plausibles; no demuestra su conectividad.'),
'B38':('C04 C02 C03 C01','Cambio a C04, primero en dos semillas, seguido de C02 que está entre los dos primeros en todas. La elección inicial por identificador carecía de evidencia. Ninguna opción explica bien 222.039 y la abstención permanece; no convierto la mayoría del modelo en confianza alta.'),
'B39':('C04 C06 C03 C01','Mantengo C04 por la distinción 162.032 frente a 162.053 y los fragmentos cafeoilo/tartárico. Solo una semilla coincide, pero las alternativas no reúnen esas evidencias. C06 precede ahora a C03 por el apoyo del modelo.'),
'B40':('C12 C01 C03 C06 C16 C20 C21','Mantengo C12, preferido por dos semillas. El par 126 -> 98 y la secuencia 255 -> 238 respaldan ambas mitades; C01 sigue segundo porque explica varios productos importantes. El modelo refuerza la elección sin reemplazar la evidencia química.')
}
assert set(choices)==set(cases)
out=[]
for a in A:
    bid=a['case_id'];prefix,reason=choices[bid];prefix=prefix.split()
    assert len(prefix)==len(set(prefix))
    c=cases[bid];ids={m['candidate_id'] for m in c['candidates']};assert set(prefix)<=ids
    tail=[x for x in a['ranking'] if x not in prefix]
    remaining=[m for m in c['candidates'] if m['candidate_id'] not in prefix+tail]
    def score(m):return sum(v['one_cut_intensity']+.6*v['two_cut_extra'] for v in m['chemical_evidence'])/len(m['chemical_evidence'])
    tail += [m['candidate_id'] for m in sorted(remaining,key=lambda m:(-score(m),m['candidate_id']))]
    ranking=(prefix+tail)[:min(25,len(ids))]
    out.append(dict(case_id=bid,ranking=ranking,confidence=a['confidence'],would_abstain_from_exact_identity=a['would_abstain_from_exact_identity'],
        phase_A_top1=a['ranking'][0],top1_changed=ranking[0]!=a['ranking'][0],manually_ordered_prefix=prefix,reason=reason,
        tail_rule='Retain phase-A ranking after revised manual prefix; any additional positions use the same untrained chemical-coverage rule.'))
(HERE/'draft_B.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(recorded=len(out),top1_changes=sum(r['top1_changed'] for r in out),labels_read=False)))
