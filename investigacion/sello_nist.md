# Sello NIST: ¿de dónde vienen los pesos de ICEBERG y GLACIER que usamos?

Medido el 2026-12-13. Descarga autorizada por Arturo el 12-dic a las 22:04 UTC. Los ficheros bajados
están en su propia carpeta, `exp102/sello_msg/`, y **no se han cargado en ningún momento**: solo se
han descomprimido y resumido con sha256.

Importa porque un peso entrenado con NIST no puede entrar en un envío.

## 1. La vía por la que se obtienen los pesos NIST, y que nunca usamos

El README de `coleygroup/ms-pred` dice que los pesos entrenados con NIST **solo** se consiguen
escribiendo al mantenedor con una prueba de licencia NIST'20 o posterior, y que se procesan a mano.
La alternativa pública son los pesos entrenados con **MassSpecGym**, enlazados abiertamente en
Dropbox. Nadie de este proyecto ha enviado ese correo.

## 2. Los hashes **no** coinciden, y eso por sí solo no dice nada

| fichero nuestro | tamaño | sha256 | fichero público | tamaño | sha256 |
|---|---|---|---|---|---|
| `gen.pt` | 13,89 MB | `deef0451…49bea` | `gen/best.ckpt` | 39,64 MB | `2752e31f…33109` |
| `inten.pt` | 13,15 MB | `c49e330e…d55068` | `inten_contr/best.ckpt` | 38,72 MB | `b0d87dea…640b5b` |
| `glacier.pt` | 57,73 MB | `9192e4c2…b397a12` | `glacier/best.ckpt` | 173,18 MB | `59c8d1d7…65dd2a` |

Ninguno coincide. **Pero los nombres y los tamaños son distintos, así que una no coincidencia de
hash era lo esperado**, no una señal de alarma: nuestros ficheros se llaman `gen.pt`, `inten.pt` y
`glacier.pt`, no `best.ckpt`.

## 3. Lo que sí es evidencia, y es cuantitativa

| modelo | nuestro | público | razón |
|---|---|---|---|
| gen | 13,89 MB | 39,64 MB | **0,350** |
| inten | 13,15 MB | 38,72 MB | **0,340** |
| glacier | 57,73 MB | 173,18 MB | **0,333** |

**Los tres están en un tercio del tamaño del checkpoint público, y los tres con la misma razón.**
Eso es exactamente lo que queda al quitar el estado del optimizador: un checkpoint de Lightning
guarda los pesos en fp32 más los dos momentos de Adam, también en fp32, o sea unas tres veces los
pesos. Que la razón salga 0,333-0,350 en **tres modelos de tamaños muy distintos** (14 MB, 13 MB y
58 MB) no es casualidad: es la firma de un `state_dict` extraído de esos mismos checkpoints.

## 4. Veredicto, con su límite

**Nuestros tres pesos son, con mucha probabilidad, la versión solo-pesos de los checkpoints públicos
entrenados con MassSpecGym.** Lo sostienen tres cosas independientes:

1. los pesos NIST solo se reparten por correo con licencia, y ese correo no se envió;
2. los tres checkpoints contienen **cero** ocurrencias de la cadena «nist»;
3. los tres pesan un tercio exacto de su equivalente público, la razón que deja quitar Adam.

**El límite, declarado:** esto no es una prueba criptográfica. La confirmación definitiva sería
comparar tensor por tensor nuestro `state_dict` contra el del checkpoint público, y eso **exige
cargar los ficheros descargados**, que es justo lo que esta comprobación no debía hacer. Mientras no
se haga, el estado correcto sigue siendo **`DECLARADO_SIN_NIST`**, ahora con tres indicios
convergentes en vez de uno.

## 5. Reproducir

```powershell
Get-ChildItem exp102\sello_msg\extraido -Recurse -Include *.ckpt | ForEach-Object { (Get-FileHash $_.FullName -Algorithm SHA256).Hash }
```

Los dos zip (ICEBERG 82 MB, GLACIER 181 MB) vienen de los enlaces de Dropbox que el propio README
publica, con `dl=1`.
