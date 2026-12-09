# Finales por escenario del test privado (EXP93, 9-dic-2026)

Script: `exp93/finales_escenario.py`; perfil: `exp93/perfil_test_privado_pesos.json`; tabla por consulta: `exp93/tabla_357.csv`; resultado completo: `exp93/finales_escenario.json`.

## Método

- 357 consultas externas (Rypar 43, CIeaD 200, Myco 51, MFSA 40, Myco-ext 23) con las réplicas nativas de 0,531 y de las cuatro capas.
- Clase de cada consulta según lo que ya tiene en su réplica (no se re-enmascara):
  - clase 1: la verdad tiene espectros de referencia en train.parquet;
  - clase 2: sin espectro de referencia, pero la estructura está en el pool de candidatos de 0,531;
  - clase 3: ni lo uno ni lo otro.
- Pesos por *raking* (ajuste proporcional iterativo) a todos los marginales del perfil a la vez:
  - clase (escenarios base 28/20/52, alt 16/45/39, estrés 15/25/60);
  - polaridad 45/39/16;
  - vía química «privado»;
  - masa neutra (quintiles de las 250 NP de Enveda);
  - bloque: congéneres (Rypar, MFSA) 0,25, estándares variados 0,75.
  - Tope de 10× la media.
- ΔMRR@25 frente a 0,531, con IC 95 % por bootstrap de familias (andamios).

## Hallazgo estructural

- **Ninguna de las 357 consultas es de clase 1.** Los paneles se construyeron con moléculas sin espectro en train: 299 son clase 2 y 58 clase 3. Los escenarios solo cambian la proporción clase 2 / clase 3.
- El riesgo en clase 1 (estropear una coincidencia exacta de biblioteca) no se puede medir con estos paneles. Lo cubren el test visible y el LB público: Exp64 y el brazo 1 conservan los primeros puestos de 0,531 en el test visible (paridad 400/400 de la base, y las capas solo reordenan dentro de la lista).
- Solo negativo: 15 consultas. Ninguna capa cambia nada en ellas (Δ = 0).

## Resultados (ΔMRR@25 frente a 0,531)

| Escenario | Exp64 | FRNet + cola (brazo 1) | FRNet solo | Exp19 solo cola |
|---|---|---|---|---|
| uniforme (ESS 357) | +0,0296 [0,015; 0,046] | +0,0145 [0,004; 0,026] | +0,0140 [0,004; 0,026] | +0,0003 [0,000; 0,001] |
| base (ESS 82) | +0,0201 [0,009; 0,035] | +0,0071 [0,002; 0,016] | +0,0054 [0,001; 0,014] | +0,0016 [0,000; 0,005] |
| alt (ESS 123) | +0,0242 [0,009; 0,045] | +0,0147 [0,003; 0,034] | +0,0142 [0,002; 0,034] | +0,0004 [0,000; 0,001] |
| estrés (ESS 82) | +0,0201 [0,009; 0,035] | +0,0071 [0,002; 0,016] | +0,0054 [0,001; 0,014] | +0,0016 [0,000; 0,005] |

**Primeros puestos frente a 0,531:**
- Exp64: +23 / −7.
- Brazo 1 y FRNet: +12 / −4.
- Cola sola: 0 / 0.
- En clase 1: 0 pérdidas en todos los candidatos (no hay consultas de clase 1).

### Por estrato (escenario base)

- **Clase 2:**
  - Exp64 +0,025 [0,011; 0,043]
  - Brazo 1 +0,008 [0,001; 0,019]
- **Clase 3:** todos +0,004 [0; 0,015] (un rescate común).
- **Polaridad:**
  - Ambas: Exp64 +0,019 [0,005; 0,038].
  - Solo positivo: Exp64 +0,025 [0,007; 0,049].
  - Solo negativo: 0.
- **Vía:**
  - Terpenoides: Exp64 +0,023 [0,004; 0,053].
  - Policétidos: Exp64 +0,067 [−0,004; 0,156].
  - Shikimato: Exp64 +0,014 [0; 0,041].
  - Alcaloides (22): 0 en todos.
- **Bloque:**
  - Estándares: Exp64 +0,022 [0,008; 0,040].
  - Congéneres: Exp64 +0,015 [0; 0,043].

## En qué escenario pierde cada candidato

- **Exp64:** no pierde en ninguno de los cuatro escenarios. El límite inferior del IC es > 0 en todos.
- **FRNet + cola (brazo 1):** no pierde en ninguno; IC > 0 en todos.
- **FRNet solo:** no pierde en ninguno; IC > 0, pero siempre por debajo del brazo 1.
- **Exp19 solo cola:** no pierde, pero su ganancia es ~0; no aporta.

## Elección

Las 2 finales que no pierden ni en el escenario base ni en el de estrés, y que maximizan la ganancia:

1. **Exp64** (ref. 59612401): la mejor en todos los escenarios.
2. **FRNet + cola (brazo 1)** (ref. 59618238): la segunda en todos, y más conservadora.
   - Mismas pérdidas de primeros puestos que FRNet solo, con más ganancia.

Se mantiene la elección provisional. Advertencia: el ESS baja a ~82 al reponderar y la clase 1 no está representada. Por eso, el LB público de Exp64 y del brazo 1 (todavía pendiente) es el control de clase 1.
