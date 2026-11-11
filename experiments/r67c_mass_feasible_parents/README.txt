R67C — selector de padres por factibilidad de masa, APARCADO
2026-11-05. No lanzado: R67B cumplió su gate y la prioridad pasó a integración
completa de mass_delta_only en R68. No combinar este selector con ese experimento.

Interfaz lista:
    with GenerationPatch(E,hooks_v1,'baseline_observer') as g:
        with MassFeasibleParents(E,hooks_v1.derive,mode='mass_feasible') as s:
            g.query_id = s.query_id = opaque_id
            result = V.run(spectra,target)
            g.write_last_audit(generation_path)
            s.write_last_audit(seed_path)
Control disponible: mode='original_top6', pasa la misma lista original al generador.

Registra todos los hasta100análogos(rank,SID,SMILES,masa,delta,similitud,ncombos,
umbral,selecciónoriginal/actual), usando solo observaciones y biblioteca pública.
Selecciona primeros6sim>=0.3 con matching_transforms(original,1/2pasos) no vacío.
No cambia E._last_an,propagación/familias,gramática,pesos ni presupuestos6/60/150/800.
Rechaza uso anidado dentro de un brazo de reparación R67B; el comparativo es de
semillas solamente. Setterquery_id limpia auditoría para evitar arrastre si no se
genera. Contextos restauran funciones incluso ante excepción.

4pruebasCPU1pasan(.30s): controlparidadoriginal, padreposterior factible, umbral/
selecciónvacía, restauración, presupuestosyprohibición de tratamientos combinados.
    .venv\Scripts\python.exe -I experiments\r67c_mass_feasible_parents\test_parent_selection.py
Son fixtures conocidos, no una validación molecular. Sin GPU, red o respuestas.
