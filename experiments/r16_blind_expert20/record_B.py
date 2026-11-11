"""Second manual pass after model assistance, before truth access."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
assert not (HERE/'draft_B.json').exists()
f=read(HERE/'freeze_A.json');assert hashlib.sha256((HERE/'predictions_A.json').read_bytes()).hexdigest()==f['predictions_sha256']
A=read(HERE/'predictions_A.json');cases={c['case_id']:c for c in read(HERE/'phase_A_cases.json')}
choices={
'B01':('C21 C12 C10','Mantengo la hipótesis de poliol policíclico. Las tres semillas discrepan y sus líderes nitrogenados no explican las deshidrataciones nominales. El modelo no soluciona el problema de precisión de esta adquisición.'),
'B02':('C34 C33 C07 C36 C13 C28','Cambio el desempate de regioisómeros aC34: dos semillas lo sitúan primero y la restante segundo. C33 recibe el segundo lugar por apoyo de las tres semillas. Sigue siendo baja confianza; no apareció una prueba espectral nueva de posición.'),
'B03':('C11 C18 C01 C09 C27 C31','MantengoC11/C18; dos semillas prefierenC11 y unaC18. AgregoC01 tercero por coincidencia de las tres semillas y su región difluorada, sin borrar las contradicciones entre polaridades.'),
'B04':('C04 C03 C02 C01 C06 C05','MantengoC04 por la secuencia126→98 y el núcleo policíclico. Dos semillas también lo prefieren; la primaria elige una amida grasa. C02 sube entre alternativas pero no reemplaza la evidencia química.'),
'B05':('C09 C23 C13 C19 C15 C06 C12','MantengoC09: dos semillas lo prefieren y es coherente con las señales de alta energía. La primaria favoreceC23, que pasa al segundo lugar. No aumento la confianza a alta.'),
'B06':('C07 C02 C06 C10 C03 C11','MantengoC07 pese a que ninguna semilla lo pone primero. Los líderes sulfonamídicos no explican el fragmento cloro-fluorobencilo143.0058 y la pérdida de etilpiperazina en conjunto. No se observó acompañante145 claro, por lo que no añado una afirmación isotópica.'),
'B07':('C25 C03 C01 C26 C11 C30 C15','Mantengo provisionalmenteC25 por la pareja111/142, pero suboC03/C01 al segundo/tercer lugar porque concentran el apoyo del modelo. Los modelos no proporcionan una explicación nueva de65.999; este caso sigue sin identificación segura.'),
'B08':('C01 C02 C03 C04','MantengoC01 por pérdida de metanol y fragmentos de la región oxigenada. Cada semilla tiene un líder distinto; ese desacuerdo no invalida la evidencia específica del éster metílico. C02 pasa segundo por los rankings.'),
'B09':('C08 C05 C03 C09 C07','MantengoC08: sólo una semilla lo prefiere, pero las otras líderes no contienen azufre y no explican71.990/99.985 junto con la serieNH3/HF. Se conserva la objeción del ion257.019.'),
'B10':('C04 C01 C03 C02','MantengoC04, que también lidera la primaria; las otras semillas discrepan. La decisión sigue apoyada en la vista protonada de mejor precisión, no en promediar indiscriminadamente todos los espectros.'),
'B11':('C10 C35 C15 C25 C16 C22','Mantengo el par bisfenólicoC10/C35. El modelo propone estructuras variadas y no hay consenso; varias coincidencias de pérdidas pequeñas son genéricas. Las pérdidas de metilo y133.065 conservan prioridad química, con regioquímica sin resolver.'),
'B12':('C04 C03 C01 C02','MantengoC04: las tres semillas coinciden y la distinción entre86.097/86.060 aporta evidencia independiente del ranking. Sólo se ajusta el orden de alternativas lejanas.'),
'B13':('C02 C14 C06 C24 C10 C08 C32 C26','Cambio aC02, conservando baja confianza. Está en los dos primeros lugares de las tres semillas;C14 queda segundo. Al reconsiderar la química, los iones pequeños a40–80eV no prueban que el precursor tenga un anillo aromático: un esqueleto nitrogenado policíclico también puede generarlos. Las señales247/245 son compatibles con pérdida deagua y deshidrogenación desde unN-óxido, pero no lo demuestran. No afirmo un mecanismo único.'),
'B14':('C04 C01 C05 C03 C02','Cambio aC04 porque las tres semillas coinciden y mi elecciónC01 tenía escaso apoyo. Es un desempate asistido, no una identificación química validada; los iones principales siguen sin explicarse.'),
'B15':('C14 C04 C15 C10 C22 C08 C13 C03 C05 C17','Cambio provisionalmente aC14: dos semillas lo prefieren y las tres priorizan candidatos nitrogenados. Mi propuesta terpenoide carecía de fragmentos compatibles, así que no debe imponerse sólo por el error del precursor. La incertidumbre continúa muy alta y mantendría abstención.'),
'B16':('C05 C02 C29 C07 C20 C10','MantengoC05 aunque dos semillas eligenC02. C05 explica el ion223 temprano y98 tardío junto con pérdida68;C02 no explica de manera sencilla el ion223 dominante. C02 sube segundo como alternativa del modelo.'),
'B17':('C08 C01 C06 C07 C03','MantengoC08, preferido por la primaria. Las otras semillas difieren, pero las masas exactas de las dos mitades y pérdidasNH3/HCN pesan más que las coincidencias permisivas de candidatos conS.'),
'B18':('C03 C09 C06 C04 C02','MantengoC03; una semilla lo prefiere y las demás discrepan. La combinación glutamato/aminobenzoilo/heterociclo es específica y no queda explicada por el candidato sulfonamida de la primaria.'),
'B19':('C35 C02 C10 C12 C31 C25 C08','Cambio el desempate aC35, líder de dos semillas y tercero de la restante. Mantengo los cuatro aminoácidos de la familia tiocromano al frente: las señales149→115 y102 negativo respaldan el grupo, no la posición exacta del aminoácido.'),
'B20':('C07 C03 C04 C18 C06','MantengoC07 pese al voto de dos semillas porC03. El desplazamiento199.016→220.998 entreH/Na y el acompañante deCl aportan evidencia que los líderes sinCl no explican.')
}
assert set(choices)==set(cases)
out=[]
for a in A:
    bid=a['case_id'];prefix,reason=choices[bid];prefix=prefix.split();assert len(prefix)==len(set(prefix))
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
