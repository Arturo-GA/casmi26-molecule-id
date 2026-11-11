"""Base publica 0.480 Neural Ensemble sobre el TEST real, con el contexto de candidatas exportado.

GENERADO por build.py: no editar este archivo, editar kernel_template.py y volver a generar.

Qué corre y por qué asi: el notebook publico 0.480 difiere del 0.479 que ya esta fijado en nuestro
dataset de entrada SOLO en dos celdas de codigo (verificado: el blob congelado FROZEN_B64 y los
modulos runner.py, neural_scores.py y consensus.py son byte a byte identicos). Este kernel arranca
del 0.479 fijado por sha256, sustituye esas dos celdas por las del 0.480 comprobando el sha256 de
cada una, y ejecuta el resultado con la competencia real montada, de modo que escribe su
submission.csv para las 400 moleculas. No hace falta subir ningun dataset nuevo.

Lo que anade el 0.480: busca bajo /kaggle/input un segundo bundle de scorer (final_model.pt junto a
config_used.json, excluyendo el publico) y promedia los dos scorers neurales por molecula,
0.5*z(publico) + 0.5*z(nuestro). Ese segundo modelo se adjunta como salida del notebook publico
bgunshui/casmi26-scorer-train-public, que entrena el kit publico de sanpier solo sobre el
train.parquet oficial, con external_paths vacio y 80 epocas en vez de 16; sin NIST y sin datos
externos (fuente leida y archivada en research/review_20261103/alexchilton_0480/).
Si ese bundle no apareciera, el propio notebook conserva el publico y el resultado degrada al
0.479; por eso aqui se comprueba explicitamente que el promedio se aplico.

Unico parche nuestro sobre el notebook: volcar el contexto de candidatas junto a la exportacion de
evidencia que ya hace. No se cambia ningun peso, umbral ni orden. Las variantes se escriben pero no
se promueven. No entrena nada, no usa internet, no toca reservas, no envia a la competencia.
"""
import os
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONHASHSEED'] = '0'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['NUMBA_CACHE_DIR'] = '/kaggle/working/pb480_numba'
import base64, hashlib, json, shutil, sys, time, traceback
from pathlib import Path

ROOT = Path('/kaggle/working')
START = time.time()
PUBLIC_SHA256 = '913f882eff939fe4d63021eb314155279e26a2f1734882545e3d9bcd089cc3e2'   # 0.479 fijado
SOURCE_0480_SHA256 = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'                                        # 0.480 de referencia
PATCH = json.loads('''{"11": {"b64": "IyDQsuKAndCC0LLigJ3QgiBTdGFnZSBtYWNoaW5lcnk6IHByb2Nlc3MgcnVubmVyLCBjb21wYWN0IHRyYWNlLCBhbmQgdGhlIGZvdXIgc3RhZ2UgZnVuY3Rpb25zINCy4oCd0ILQsuKAndCC0LLigJ3QgtCy4oCd0ILQsuKAndCC0LLigJ3QgtCy4oCd0ILQsuKAndCC0LLigJ3QgtCy4oCd0ILQsuKAndCC0LLigJ3QgtCy4oCd0ILQsuKAndCC0LLigJ3QggppbXBvcnQgY29udGV4dGxpYiwgaW1wb3J0bGliCgpTVEFHRVMgPSBbXSAgICAgICAgICAgIyAoc3RhZ2UsIHNlY29uZHMsIHN0YXR1cykgZm9yIHRoZSBydW4gc3VtbWFyeQpTVEFHRV9NQVJLUyA9IHt9ICAgICAgIyBzdGFnZSAtPiBbKGZyb3plbiBjZWxsLCBTVEFSVC9ET05FLCBzZWNvbmRzIHNpbmNlIHN0YWdlIHN0YXJ0KV0KRlJPWkVOX1NUQUdFID0gewogICAgMjogJ09mZmljaWFsIFJES2l0IDIwMjYuMDMuMycsIDY6ICdDb21wZXRpdGlvbiBmaWxlcycsIDk6ICdBc3NldCBpbnZlbnRvcnknLCAxMjogJ0RvY3VtZW50YXRpb24gcHJpb3IgdGFibGUnLAogICAgMTQ6ICdQcmlvciBiZW5jaG1hcmsgdGFibGUnLCAxNjogJ05hdHVyYWwtcHJvZHVjdCBwYW5lbCcsIDE4OiAnTmF0dXJhbC1wcm9kdWN0IGtub3dsZWRnZSB0YWJsZScsCiAgICAyNjogJ0RhdGFzZXRzLCBwcmlvcnMgYW5kIHdoZWVscycsIDI3OiAnRGV0ZXJtaW5pc20gcGF0Y2gnLCAyODogJ1ByZWZsaWdodCcsIDMwOiAnQ29tbWl0IG9yIHJlcnVuIHN3aXRjaCcsCiAgICAzMjogJ0VuZ2luZSAyINCSwrcgdHdvIHJhbmtlcnMnLCAzNDogJ1B1YkNoZW0gY2hhbm5lbCcsIDM2OiAnRW5naW5lIDEg0JLCtyBsaWJyYXJ5LCBwb29sLCBzcGVjdHJ1bSBjYWNoZScsCiAgICAzNzogJ0VuZ2luZSAxINCSwrcgbW9kZWxzIGFuZCByYW5rZXJzJywgMzk6ICdFbmdpbmUgMSDQksK3IGNhbmRpZGF0ZSBsaXN0cycsIDQxOiAnR0xBQ0lFUiArIElDRUJFUkcgZm9yd2FyZCBtb2RlbHMnLAogICAgNDM6ICdHYXRlZCBQdWJDaGVtIG1lcmdlJywgNDU6ICdUd28tZW5naW5lIGZ1c2lvbicsIDQ4OiAnTWV0cmljIGF1ZGl0IGFuZCBzYWZlIHRhaWwnLCA0OTogJ01ldHJpYy1pZGVudGl0eSBmdXNpb24nLAogICAgNTA6ICdQb3N0ZmxpZ2h0IHJlY29yZCcsIDUxOiAnRnJhZ21lbnQgc2NvcmUgZ2FwJywgNTI6ICdXaW5kb3ctNDAgb3ZlcmxheScsIDUzOiAnRW5naW5lIDIgcmFuay0yIHBsYWNlbWVudCcsCiAgICA1NDogJ0V4ZWN1dGlvbiByZWNlaXB0JywgNTY6ICdFeGFtcGxlIGFuc3dlciB0YWJsZSd9CkNFTExfTUFSSyA9IHJlLmNvbXBpbGUocideUElQRUxJTkUgQ0VMTCAoXGQrKSAoU1RBUlR8RE9ORSknKQpLRVlfTElORSA9IHJlLmNvbXBpbGUocidGQUlMRUR8RVJST1J8VHJhY2ViYWNrfG1lcmdlIHN0YXRzfFJBTksyX09WRVJMQVl8RVhQT1JURUQgRlJPWkVOfE5FVVJBTCBGRUFUVVJFU3wnCiAgICAgICAgICAgICAgICAgICAgICByJ05FVVJBTCBpbnB1dCBmYWlsdXJlc3xPVVRTSURFUlN8ZW5naW5lIGxpc3RzIFxkKyB8cHViY2hlbSBsaXN0cyBcZCt8ZXJyb3JzIFxkKyBcfCcpCkJBU0VMSU5FID0gUk9PVCAvICdzdWJtaXNzaW9uX2Jhc2VsaW5lMDQ2NS5jc3YnClZBUklBTlRTX0RJUiA9IFJPT1QgLyAndmFyaWFudHMnClJFU0NVRV9TTE9UUyA9IHsnVjMnOiAzLCAnQ1VTVE9NJzogaW50KENVU1RPTS5nZXQoJ3Jlc2N1ZScsIDApKX0uZ2V0KFZBUklBTlQsIDApClBJUEVMSU5FX0RPTkUgPSBORVVSQUxfT0sgPSBPVVRTSURFUlNfT0sgPSBDT05TRU5TVVNfT0sgPSBGYWxzZQpSRVBPUlQsIE1PVkVTLCBTVUJNSVRURUQsIGNvbnNlbnN1cyA9IHt9LCBwZC5EYXRhRnJhbWUoKSwgTm9uZSwgTm9uZQoKCmRlZiBydW5fc3RhZ2UoYXJncywgbG9nLCBuYW1lLCBxdWlldD1Ob25lKToKICAgICIiIlJ1biBvbmUgc3RhZ2UgaW4gaXRzIG93biBwcm9jZXNzOyBrZWVwIHRoZSBmdWxsIGxvZyBvbiBkaXNrIGFuZCBwcmludCBhIGNvbXBhY3QgdHJhY2UuIiIiCiAgICBxdWlldCA9IFFVSUVUX0xPR1MgaWYgcXVpZXQgaXMgTm9uZSBlbHNlIHF1aWV0CiAgICBlbnYgPSB7Kipvcy5lbnZpcm9uLCAnUFlUSE9OSEFTSFNFRUQnOiAnMCcsICdQWVRIT05VTkJVRkZFUkVEJzogJzEnfQogICAgZW52LnBvcCgnSU5DX1BBTkVMJywgTm9uZSkKICAgIHQwLCBtYXJrcywgdGFpbCA9IHRpbWUudGltZSgpLCBbXSwgY29sbGVjdGlvbnMuZGVxdWUobWF4bGVuPTE1MCkKICAgIHByaW50KGYn0LLigJPCtiB7bmFtZX0nLCBmbHVzaD1UcnVlKQogICAgd2l0aCBvcGVuKGxvZywgJ3cnKSBhcyBoYW5kbGU6CiAgICAgICAgcHJvYyA9IHN1YnByb2Nlc3MuUG9wZW4oW3N0cihhKSBmb3IgYSBpbiBhcmdzXSwgY3dkPVJPT1QsIGVudj1lbnYsIHN0ZG91dD1zdWJwcm9jZXNzLlBJUEUsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgc3RkZXJyPXN1YnByb2Nlc3MuU1RET1VULCB0ZXh0PVRydWUsIGJ1ZnNpemU9MSkKICAgICAgICBmb3IgbGluZSBpbiBwcm9jLnN0ZG91dDoKICAgICAgICAgICAgaGFuZGxlLndyaXRlKGxpbmUpOyBoYW5kbGUuZmx1c2goKQogICAgICAgICAgICB0ID0gdGltZS50aW1lKCkgLSB0MAogICAgICAgICAgICB0YWlsLmFwcGVuZChsaW5lKQogICAgICAgICAgICBtID0gQ0VMTF9NQVJLLm1hdGNoKGxpbmUpCiAgICAgICAgICAgIGlmIG06CiAgICAgICAgICAgICAgICBjZWxsLCBraW5kID0gaW50KG0uZ3JvdXAoMSkpLCBtLmdyb3VwKDIpCiAgICAgICAgICAgICAgICBtYXJrcy5hcHBlbmQoKGNlbGwsIGtpbmQsIHQpKQogICAgICAgICAgICAgICAgaWYgcXVpZXQgYW5kIGtpbmQgPT0gJ0RPTkUnIGFuZCBjZWxsIGluIEZST1pFTl9TVEFHRToKICAgICAgICAgICAgICAgICAgICBzdGFydCA9IG5leHQoKHMgZm9yIGMsIGssIHMgaW4gcmV2ZXJzZWQobWFya3MpIGlmIGMgPT0gY2VsbCBhbmQgayA9PSAnU1RBUlQnKSwgdCkKICAgICAgICAgICAgICAgICAgICBpZiB0IC0gc3RhcnQgPj0gMToKICAgICAgICAgICAgICAgICAgICAgICAgcHJpbnQoZicgINCy0ZrigJwge3QgLyA2MDo2LjFmfSBtaW4gICB7RlJPWkVOX1NUQUdFW2NlbGxdOjw0MHN9IHt0IC0gc3RhcnQ6OCwuMGZ9IHMnLCBmbHVzaD1UcnVlKQogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgaWYgbm90IHF1aWV0OgogICAgICAgICAgICAgICAgaWYgbGVuKGxpbmUpIDwgNTAwMDoKICAgICAgICAgICAgICAgICAgICBwcmludChsaW5lLCBlbmQ9JycsIGZsdXNoPVRydWUpCiAgICAgICAgICAgIGVsaWYgS0VZX0xJTkUuc2VhcmNoKGxpbmUpIGFuZCBsZW4obGluZSkgPCA4MDA6CiAgICAgICAgICAgICAgICBwcmludCgnICAgICAgJyArIGxpbmUuc3RyaXAoKVs6MTgwXSwgZmx1c2g9VHJ1ZSkKICAgICAgICBzdGF0dXMgPSBwcm9jLndhaXQoKQogICAgc2Vjb25kcyA9IHRpbWUudGltZSgpIC0gdDAKICAgIFNUQUdFX01BUktTW25hbWVdID0gbWFya3MKICAgIFNUQUdFUy5hcHBlbmQoKG5hbWUsIHNlY29uZHMsICdvaycgaWYgc3RhdHVzID09IDAgZWxzZSBmJ2V4aXQge3N0YXR1c30nKSkKICAgIGlmIHN0YXR1czoKICAgICAgICBwcmludCgnJy5qb2luKHRhaWwpKQogICAgICAgIHJhaXNlIFJ1bnRpbWVFcnJvcihmJ3tuYW1lfSBmYWlsZWQgd2l0aCBleGl0IGNvZGUge3N0YXR1c307IGZ1bGwgbG9nOiB7bG9nfScpCiAgICBwcmludChmJyAgZG9uZSBpbiB7bWludXRlcyhzZWNvbmRzKX0nLCBmbHVzaD1UcnVlKQogICAgcmV0dXJuIHNlY29uZHMKCgpkZWYgbWF0ZXJpYWxpc2Vfc291cmNlcygpOgogICAgIiIiU3RhZ2UgMDogd3JpdGUgYW5kIHZlcmlmeSB0aGUgcGlubmVkIHNvdXJjZXMsIGZpbmQgdGhlIG5ldXJhbCBidW5kbGUsIGluc3RhbGwgdGhlIG9mZmljaWFsIFJES2l0LiIiIgogICAgZ2xvYmFsIEZST1pFTgogICAgdDAgPSB0aW1lLnRpbWUoKQogICAgZm9yIG5hbWUsIHRleHQgaW4gTU9EVUxFUy5pdGVtcygpOgogICAgICAgIChDT0RFIC8gbmFtZSkud3JpdGVfdGV4dCh0ZXh0KQogICAgICAgIGFzc2VydCBoYXNobGliLnNoYTI1NigoQ09ERSAvIG5hbWUpLnJlYWRfYnl0ZXMoKSkuaGV4ZGlnZXN0KCkgPT0gTU9EVUxFX1NIQTI1NltuYW1lXSwgbmFtZQogICAgRlJPWkVOID0gQ09ERSAvICdmcm96ZW5fMDQ2NS5pcHluYicKICAgIEZST1pFTi53cml0ZV9ieXRlcyhiYXNlNjQuYjY0ZGVjb2RlKEZST1pFTl9CNjQpKQogICAgYXNzZXJ0IGhhc2hsaWIuc2hhMjU2KEZST1pFTi5yZWFkX2J5dGVzKCkpLmhleGRpZ2VzdCgpID09IEZST1pFTl9TSEEyNTYsICdQaW5uZWQgcGlwZWxpbmUgc291cmNlIGRpZmZlcnMnCiAgICBhc3NlcnQgc3lzLnZlcnNpb25faW5mb1s6Ml0gaW4gKCgzLCAxMiksICgzLCAxMykpLCAnUHl0aG9uIDMuMTIgb3IgMy4xMyBpcyByZXF1aXJlZCcKICAgIGlmIHN0cihDT0RFKSBub3QgaW4gc3lzLnBhdGg6CiAgICAgICAgc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihDT0RFKSkKICAgIGZyb20gYnVuZGxlIGltcG9ydCBmaW5kX2J1bmRsZQogICAgZnJvbSBwYXRobGliIGltcG9ydCBQYXRoIGFzIF9CUGF0aAogICAgZGVmIF9maW5kX2J1bmRsZV9zYWZlKCk6CiAgICAgICAgdHJ5OgogICAgICAgICAgICByZXR1cm4gZmluZF9idW5kbGUoc3RyKElOUFVUKSwgUk9PVCwgTU9ERUxfUElOUykKICAgICAgICBleGNlcHQgQXNzZXJ0aW9uRXJyb3I6CiAgICAgICAgICAgIF9jYW5kcyA9IFtwLnBhcmVudCBmb3IgcCBpbiBfQlBhdGgoJy9rYWdnbGUvaW5wdXQnKS5yZ2xvYignZmluYWxfbW9kZWwucHQnKQogICAgICAgICAgICAgICAgICAgICAgaWYgKHAucGFyZW50IC8gJ2NvbmZpZy5qc29uJykuaXNfZmlsZSgpIGFuZCAnY2FzbWktc3BlY3RydW0tbW9kZWwtdjEnIGluIHN0cihwKV0KICAgICAgICAgICAgcHJpbnQoJ0JVTkRMRSBGQUxMQkFDSyBjYW5kaWRhdGVzJywgbGVuKF9jYW5kcyksIGZsdXNoPVRydWUpCiAgICAgICAgICAgIGFzc2VydCBfY2FuZHMsICdwdWJsaWMgbW9kZWwgYnVuZGxlIG5vdCBmb3VuZCcKICAgICAgICAgICAgcmV0dXJuIHN0cihzb3J0ZWQoX2NhbmRzLCBrZXk9bGFtYmRhIHA6IGxlbihzdHIocCkpKVswXSkKICAgIGJ1bmRsZSA9IF9maW5kX2J1bmRsZV9zYWZlKCkKICAgIChDT0RFIC8gJ2Jvb3RzdHJhcC5weScpLndyaXRlX3RleHQoJycuam9pbihqc29uLmxvYWRzKEZST1pFTi5yZWFkX3RleHQoKSlbJ2NlbGxzJ11bMl1bJ3NvdXJjZSddKSkKICAgIHJ1bl9zdGFnZShbc3lzLmV4ZWN1dGFibGUsIENPREUgLyAnYm9vdHN0cmFwLnB5J10sIFJPT1QgLyAnYm9vdHN0cmFwLmxvZycsICdPZmZpY2lhbCBSREtpdCB3aGVlbCcsIHF1aWV0PUZhbHNlKQogICAgU1RBR0VTWy0xXSA9ICgnU291cmNlcyBhbmQgUkRLaXQgd2hlZWwnLCB0aW1lLnRpbWUoKSAtIHQwLCAnb2snKQogICAgdGlsZXMoWygnUGlwZWxpbmUgc291cmNlJywgRlJPWkVOX1NIQTI1Nls6MTJdICsgJ9Cy0ILCpicsICdTSEEtMjU2IHZlcmlmaWVkJyksCiAgICAgICAgICAgKCdIZWxwZXIgbW9kdWxlcycsIGYne2xlbihNT0RVTEVTKX0nLCAnNiBwdWJsaWMgKyAyIG5ldywgU0hBLTI1NiB2ZXJpZmllZCcpLAogICAgICAgICAgICgnTmV1cmFsIGJ1bmRsZScsIFBhdGgoYnVuZGxlKS5uYW1lLCAnNCBmaWxlcywgU0hBLTI1NiB2ZXJpZmllZCcpLAogICAgICAgICAgICgnU3RhZ2UgMCcsIG1pbnV0ZXModGltZS50aW1lKCkgLSB0MCksICdpbmNsdWRpbmcgdGhlIHdoZWVsIGluc3RhbGwnKV0pCiAgICByZXR1cm4gYnVuZGxlCgoKZGVmIHJ1bl9wdWJsaWNfcGlwZWxpbmUoKToKICAgICIiIlN0YWdlIDE6IGV2ZXJ5IGNlbGwgb2YgdGhlIHBpbm5lZCBwaXBlbGluZSBpbiBvbmUgcHJvY2VzcywgdGhlbiB0aGUgZXhwb3J0IG9mIGl0cyBmaW5hbCBsaXN0cy4iIiIKICAgIGlmIG5vdCBSVU5fUElQRUxJTkU6CiAgICAgICAgbm90ZSgnRmFzdCBjb21taXQuJywgJ1RoZSBwaXBlbGluZSBpcyBza2lwcGVkIGluIHRoaXMgY29tbWl0IHJ1bjsgdGhlIHNjb3JpbmcgcmVydW4gZXhlY3V0ZXMgZXZlcnkgc3RhZ2UuJywgQkxVRSkKICAgICAgICByZXR1cm4gRmFsc2UKICAgIGFzc2VydCBub3QgKFJPT1QgLyAnd29yay9zcGVjX21ldGEucGFycXVldCcpLmV4aXN0cygpIGFuZCBub3QgKFJPT1QgLyAnc3VibWlzc2lvbi5jc3YnKS5leGlzdHMoKSwgXAogICAgICAgICdTdGFydCBmcm9tIGEgZnJlc2ggc2Vzc2lvbiAoUnVuIEFsbCBhZnRlciBhIHJlc3RhcnQpJwogICAgc2Vjb25kcyA9IHJ1bl9zdGFnZShbc3lzLmV4ZWN1dGFibGUsIENPREUgLyAncnVubmVyLnB5JywgRlJPWkVOLCBGUk9aRU5fU0hBMjU2LCBST09UXSwKICAgICAgICAgICAgICAgICAgICAgICAgUk9PVCAvICdzdWJtaXNzaW9uX3BpcGVsaW5lLmxvZycsICdQdWJsaWMgMC40NjUgcGlwZWxpbmUnKQogICAgcmVjZWlwdCA9IGpzb24ubG9hZHMoKFJPT1QgLyAnZXhlY3V0aW9uX3JlY2VpcHQuanNvbicpLnJlYWRfdGV4dCgpKQogICAgZnVsbCA9IHJlY2VpcHRbJ2lzX2Z1bGxfcnVuJ10KICAgIHRpbGVzKFsoJ01vbGVjdWxlcyByYW5rZWQnLCBmIntyZWNlaXB0Wydwcm9jZXNzZWRfbW9sZWN1bGVzJ106LH0iLCAnaGlkZGVuIHRlc3QnIGlmIGZ1bGwgZWxzZSAndmlzaWJsZSBzbW9rZSBzdWJzZXQnKSwKICAgICAgICAgICAoJ0Fuc3dlciByb3dzJywgZid7bGVuKFNBTVBMRV9JRFMpOix9JywgJ2FsbCByYW5rZWQnIGlmIGZ1bGwgZWxzZSAncGxhY2Vob2xkZXJzIGVsc2V3aGVyZScpLAogICAgICAgICAgICgnUGlwZWxpbmUgdGltZScsIG1pbnV0ZXMoc2Vjb25kcyksICdvbmUgcHJvY2VzcywgZXZlcnkgY2VsbCcpLAogICAgICAgICAgICgnQmFzZWxpbmUgZmlsZScsIEJBU0VMSU5FLm5hbWUsICdrZXB0IGZvciByZWZlcmVuY2UnKV0pCiAgICByZXR1cm4gVHJ1ZQoKCmRlZiBzY29yZV9maW5hbF9saXN0cygpOgogICAgIiIiU3RhZ2UgMmE6IHRoZSBwdWJsaWMgc2NvcmVyIG9uIGV4YWN0bHkgdGhlIGV4cG9ydGVkIGNhbmRpZGF0ZXMuIiIiCiAgICB0cnk6CiAgICAgICAgcnVuX3N0YWdlKFtzeXMuZXhlY3V0YWJsZSwgQ09ERSAvICduZXVyYWxfc2NvcmVzLnB5JywgQlVORExFLCAnZmluYWxfbW9kZWwucHQnLAogICAgICAgICAgICAgICAgICAgUk9PVCAvICdmcm96ZW5fY2FuZGlkYXRlX2V2aWRlbmNlLnBhcnF1ZXQnLCBST09UIC8gJ2VmZmVjdGl2ZV9xdWVyeV9zcGVjdHJhLnBhcnF1ZXQnLAogICAgICAgICAgICAgICAgICAgUk9PVCAvICduZXVyYWxfY2FuZGlkYXRlX2ZlYXR1cmVzLnBhcnF1ZXQnLCAnY3VkYSddLAogICAgICAgICAgICAgICAgICBST09UIC8gJ3N1Ym1pc3Npb25fbmV1cmFsLmxvZycsICdOZXVyYWwgc2NvcmVyINCSwrcgZmluYWwgbGlzdHMnKQogICAgICAgIHJldHVybiBUcnVlCiAgICBleGNlcHQgRXhjZXB0aW9uIGFzIGV4YzoKICAgICAgICBub3RlKCdOZXVyYWwgc2NvcmVyIGZhaWxlZC4nLCBmJ1RoZSAwLjQ2NSBhbnN3ZXJzIHdpbGwgYmUgc3VibWl0dGVkLiB7dHlwZShleGMpLl9fbmFtZV9ffToge3N0cihleGMpWzozMDBdfScsIFJFRCkKICAgICAgICByZXR1cm4gRmFsc2UKCgpkZWYgc2NvcmVfb3V0c2lkZV9jYW5kaWRhdGVzKG5lZWRlZCk6CiAgICAiIiJTdGFnZSAyYiAob3B0aW9uYWwpOiBjb2xsZWN0IGFuZCBzY29yZSBjYW5kaWRhdGVzIHJhbmtlZCBqdXN0IG91dHNpZGUgdGhlIGZpbmFsIGxpc3RzLiIiIgogICAgZWxhcHNlZF9oID0gKHRpbWUudGltZSgpIC0gTkJfVDApIC8gMzYwMAogICAgaWYgbm90IG5lZWRlZDoKICAgICAgICByZXR1cm4gRmFsc2UKICAgIGlmIGVsYXBzZWRfaCA+PSBUSU1FX0dVQVJEX0hPVVJTOgogICAgICAgIG5vdGUoJ1RhaWwgcmVzY3VlIHNraXBwZWQuJywgZidUaGUgc2Vzc2lvbiBoYXMgcnVuIHtlbGFwc2VkX2g6LjFmfSBoIChndWFyZCB7VElNRV9HVUFSRF9IT1VSU30gaCkuJywgWUVMTE9XKQogICAgICAgIHJldHVybiBGYWxzZQogICAgdHJ5OgogICAgICAgIHJ1bl9zdGFnZShbc3lzLmV4ZWN1dGFibGUsIENPREUgLyAnb3V0c2lkZXJzLnB5JywgRlJPWkVOLCBST09ULCBST09UIC8gJ2Zyb3plbl9jYW5kaWRhdGVfZXZpZGVuY2UucGFycXVldCcsCiAgICAgICAgICAgICAgICAgICBST09UIC8gJ291dHNpZGVyX2V2aWRlbmNlLnBhcnF1ZXQnLCBPVVRTSURFUlNfUEVSX01PTEVDVUxFXSwKICAgICAgICAgICAgICAgICAgUk9PVCAvICdvdXRzaWRlcnMubG9nJywgJ091dHNpZGUgY2FuZGlkYXRlcyDQksK3IGNvbGxlY3QnKQogICAgICAgIGlmIG5vdCBsZW4ocGQucmVhZF9wYXJxdWV0KFJPT1QgLyAnb3V0c2lkZXJfZXZpZGVuY2UucGFycXVldCcpKToKICAgICAgICAgICAgcmV0dXJuIEZhbHNlCiAgICAgICAgcnVuX3N0YWdlKFtzeXMuZXhlY3V0YWJsZSwgQ09ERSAvICduZXVyYWxfc2NvcmVzLnB5JywgQlVORExFLCAnZmluYWxfbW9kZWwucHQnLAogICAgICAgICAgICAgICAgICAgUk9PVCAvICdvdXRzaWRlcl9ldmlkZW5jZS5wYXJxdWV0JywgUk9PVCAvICdlZmZlY3RpdmVfcXVlcnlfc3BlY3RyYS5wYXJxdWV0JywKICAgICAgICAgICAgICAgICAgIFJPT1QgLyAnb3V0c2lkZXJfbmV1cmFsX2ZlYXR1cmVzLnBhcnF1ZXQnLCAnY3VkYSddLAogICAgICAgICAgICAgICAgICBST09UIC8gJ291dHNpZGVyc19uZXVyYWwubG9nJywgJ05ldXJhbCBzY29yZXIg0JLCtyBvdXRzaWRlIGNhbmRpZGF0ZXMnKQogICAgICAgIHJldHVybiBUcnVlCiAgICBleGNlcHQgRXhjZXB0aW9uIGFzIGV4YzoKICAgICAgICBub3RlKCdUYWlsIHJlc2N1ZSBkaXNhYmxlZC4nLCBmJ3t0eXBlKGV4YykuX19uYW1lX199OiB7c3RyKGV4YylbOjMwMF19JywgWUVMTE9XKQogICAgICAgIHJldHVybiBGYWxzZQoKCmRlZiBzaG93X25ldXJhbF9zdW1tYXJ5KCk6CiAgICBpZiBub3QgTkVVUkFMX09LOgogICAgICAgIHJldHVybgogICAgbmYgPSBwZC5yZWFkX3BhcnF1ZXQoUk9PVCAvICduZXVyYWxfY2FuZGlkYXRlX2ZlYXR1cmVzLnBhcnF1ZXQnKQogICAgYWN0ID0gbmZbbmYucHJvY2Vzc2VkLmFzdHlwZShib29sKV0KICAgIG5fb3V0ID0gbGVuKHBkLnJlYWRfcGFycXVldChST09UIC8gJ291dHNpZGVyX25ldXJhbF9mZWF0dXJlcy5wYXJxdWV0JykpIGlmIE9VVFNJREVSU19PSyBlbHNlIDAKICAgIHRpbGVzKFsoJ0NhbmRpZGF0ZXMgc2NvcmVkJywgZid7bGVuKGFjdCk6LH0nLCBmJ3thY3QubW9sZWN1bGVfaWQubnVuaXF1ZSgpOix9IG1vbGVjdWxlcycpLAogICAgICAgICAgICgnU2NvcmVkIG1vbGVjdWxlcycsIGYne2ludChhY3QuZ3JvdXBieSgibW9sZWN1bGVfaWQiKS5uZXVyYWxfb2suYWxsKCkuc3VtKCkpOix9JywgJ2FsbCBzcGVjdHJhIHVzYWJsZScpLAogICAgICAgICAgICgnU3BlY3RyYSBwZXIgbW9sZWN1bGUnLCBmJ3thY3QuZ3JvdXBieSgibW9sZWN1bGVfaWQiKS5uX3NwZWN0cmEuZmlyc3QoKS5tZWRpYW4oKTouMGZ9JywgJ21lZGlhbiB1c2VkIGJ5IHRoZSBzY29yZXInKSwKICAgICAgICAgICAoJ091dHNpZGUgY2FuZGlkYXRlcycsIGYne25fb3V0Oix9JywgJ3Njb3JlZCBmb3IgdGhlIHRhaWwgcmVzY3VlJyBpZiBuX291dCBlbHNlICdub3QgbmVlZGVkIGZvciB0aGlzIHZhcmlhbnQnKV0pCgoKZGVmIGJ1aWxkX2NvbnNlbnN1cygpOgogICAgIiIiU3RhZ2UgM2E6IHRoZSBwdWJsaWMgMC40NjYgZmlsZSwgaXRzIGV4YWN0IHJlYnVpbGQsIHRoZW4gZXZlcnkgdmFyaWFudC4iIiIKICAgIGdsb2JhbCBjb25zZW5zdXMKICAgIHRyeToKICAgICAgICBjb25zZW5zdXMgPSBpbXBvcnRsaWIuaW1wb3J0X21vZHVsZSgnY29uc2Vuc3VzJykKICAgICAgICBmcm9tIHN1Ym1pc3Npb24gaW1wb3J0IGFwcGx5IGFzIHB1YmxpY19hcHBseQogICAgICAgIGV2aWRlbmNlID0gUk9PVCAvICduZXVyYWxfY2FuZGlkYXRlX2ZlYXR1cmVzLnBhcnF1ZXQnCiAgICAgICAgd2l0aCBjb250ZXh0bGliLnJlZGlyZWN0X3N0ZG91dChpby5TdHJpbmdJTygpKTogICAgICAjIHRoZSBwdWJsaWMgaGVscGVyIHByaW50cyBpdHMgb3duIHJlcG9ydAogICAgICAgICAgICBwdWJsaWNfYXBwbHkoZXZpZGVuY2UsIEJBU0VMSU5FLCBST09UIC8gJ3N1Ym1pc3Npb25fcHVibGljMDQ2Ni5jc3YnLCB3ZWlnaHQ9MC4yNSwgb2Zmc2V0PTMuMCkKICAgICAgICBjb25zZW5zdXMuYnVpbGRfdmFyaWFudHMoZXZpZGVuY2UsIEJBU0VMSU5FLCBST09UIC8gJ3ZhcmlhbnRzX2NoZWNrJywgeydWMSc6IGNvbnNlbnN1cy5QUkVTRVRTWydWMSddfSwgMy4wKQogICAgICAgIG1pbmUgPSBwZC5yZWFkX2NzdihST09UIC8gJ3ZhcmlhbnRzX2NoZWNrL3N1Ym1pc3Npb25fVjEuY3N2JywgZHR5cGU9c3RyLCBrZWVwX2RlZmF1bHRfbmE9RmFsc2UpCiAgICAgICAgcHVibGljID0gcGQucmVhZF9jc3YoUk9PVCAvICdzdWJtaXNzaW9uX3B1YmxpYzA0NjYuY3N2JywgZHR5cGU9c3RyLCBrZWVwX2RlZmF1bHRfbmE9RmFsc2UpCiAgICAgICAgYXNzZXJ0IG1pbmUuZXF1YWxzKHB1YmxpYyksICdWMSBkaWZmZXJzIGZyb20gdGhlIHB1YmxpYyAwLjQ2NiBmaWxlJwogICAgICAgIHByZXNldHMgPSBkaWN0KGNvbnNlbnN1cy5QUkVTRVRTKQogICAgICAgIGlmIFZBUklBTlQgPT0gJ0NVU1RPTSc6CiAgICAgICAgICAgIHByZXNldHNbJ0NVU1RPTSddID0gZGljdCh3X3RvcD1mbG9hdChDVVNUT01bJ3dfdG9wJ10pLCB3X21pZD1mbG9hdChDVVNUT01bJ3dfbWlkJ10pLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgcmVzY3VlPWludChDVVNUT00uZ2V0KCdyZXNjdWUnLCAwKSksIGxhYmVsPSdDdXN0b20gd2VpZ2h0cycpCiAgICAgICAgcmVwb3J0LCBtb3ZlcyA9IGNvbnNlbnN1cy5idWlsZF92YXJpYW50cygKICAgICAgICAgICAgZXZpZGVuY2UsIEJBU0VMSU5FLCBWQVJJQU5UU19ESVIsIHByZXNldHMsIFJSRl9PRkZTRVQsCiAgICAgICAgICAgIFJPT1QgLyAnb3V0c2lkZXJfbmV1cmFsX2ZlYXR1cmVzLnBhcnF1ZXQnIGlmIE9VVFNJREVSU19PSyBlbHNlIE5vbmUpCiAgICAgICAgcHJpbnQoJ1YxIHJlYnVpbHQgZXhhY3RseTogdGhlIG5ldyBjb2RlIHJlcHJvZHVjZXMgdGhlIHB1YmxpYyAwLjQ2NiBmaWxlIHJvdyBmb3Igcm93LicpCiAgICAgICAgcmV0dXJuIFRydWUsIHJlcG9ydCwgbW92ZXMKICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZXhjOgogICAgICAgIG5vdGUoJ0NvbnNlbnN1cyBsYXllciBkaXNhYmxlZC4nLCBmJ3t0eXBlKGV4YykuX19uYW1lX199OiB7c3RyKGV4YylbOjQwMF19JywgUkVEKQogICAgICAgIHJldHVybiBGYWxzZSwge30sIHBkLkRhdGFGcmFtZSgpCgoKZGVmIGlkZW50aXR5X21hcCgpOgogICAga2V5cyA9IHt9CiAgICBmb3IgcGF0aCBpbiAoUk9PVCAvICduZXVyYWxfY2FuZGlkYXRlX2ZlYXR1cmVzLnBhcnF1ZXQnLCBST09UIC8gJ291dHNpZGVyX25ldXJhbF9mZWF0dXJlcy5wYXJxdWV0Jyk6CiAgICAgICAgaWYgcGF0aC5pc19maWxlKCk6CiAgICAgICAgICAgIGYgPSBwZC5yZWFkX3BhcnF1ZXQocGF0aCwgY29sdW1ucz1bJ3NtaWxlcycsICdtZXRyaWNfa2V5J10pCiAgICAgICAgICAgIGtleXMudXBkYXRlKHtzOiBrIGZvciBzLCBrIGluIHppcChmLnNtaWxlcywgZi5tZXRyaWNfa2V5KSBpZiBpc2luc3RhbmNlKGssIHN0cil9KQogICAgcmV0dXJuIGtleXMKCgpkZWYgd2VsbF9mb3JtZWQocGF0aCwgc2FtZV9jYW5kaWRhdGVzPVRydWUpOgogICAgIiIiTWluaW1hbCBjaGVja3MgdGhhdCBkbyBub3QgZGVwZW5kIG9uIHRoZSBuZXcgbW9kdWxlcy4iIiIKICAgIGYgPSBwZC5yZWFkX2NzdihwYXRoLCBkdHlwZT1zdHIsIGtlZXBfZGVmYXVsdF9uYT1GYWxzZSkKICAgIGFzc2VydCBsaXN0KGYuY29sdW1ucykgPT0gWydtb2xlY3VsZV9pZCcsICdzbWlsZXMnXSBhbmQgZi5tb2xlY3VsZV9pZC50b2xpc3QoKSA9PSBTQU1QTEVfSURTLCAncm93cycKICAgIGxpc3RzID0gZi5zbWlsZXMuc3RyLnNwbGl0KCc7JykKICAgIGFzc2VydCBsaXN0cy5tYXAobGVuKS5iZXR3ZWVuKDEsIDI1KS5hbGwoKSwgJ2xpc3QgbGVuZ3RoJwogICAgYXNzZXJ0IGxpc3RzLm1hcChsYW1iZGEgdjogYWxsKHguc3RyaXAoKSBmb3IgeCBpbiB2KSBhbmQgbGVuKHNldCh2KSkgPT0gbGVuKHYpKS5hbGwoKSwgJ1NNSUxFUycKICAgIGlmIHNhbWVfY2FuZGlkYXRlcyBhbmQgQkFTRUxJTkUuaXNfZmlsZSgpOgogICAgICAgIGIgPSBwZC5yZWFkX2NzdihCQVNFTElORSwgZHR5cGU9c3RyLCBrZWVwX2RlZmF1bHRfbmE9RmFsc2UpCiAgICAgICAgYXNzZXJ0IGFsbChzb3J0ZWQoeC5zcGxpdCgnOycpKSA9PSBzb3J0ZWQoeS5zcGxpdCgnOycpKSBmb3IgeCwgeSBpbiB6aXAoYi5zbWlsZXMsIGYuc21pbGVzKSksICdjYW5kaWRhdGVzJwoKCmRlZiBjaG9vc2VfYW5kX3N1Ym1pdCgpOgogICAgIiIiU3RhZ2UgM2I6IGNob3NlbiB2YXJpYW50IC0+IFYxIC0+IFYwIC0+IHB1YmxpYyAwLjQ2NiBmaWxlIC0+IGJhc2VsaW5lIGZpbGUgKC0+IHNhbXBsZSBpbiBhIGZhc3QgY29tbWl0KS4iIiIKICAgIHQwID0gdGltZS50aW1lKCkKICAgIGNoYWluID0gW10KICAgIGlmIENPTlNFTlNVU19PSzoKICAgICAgICBjaGFpbiArPSBbKG4sIFZBUklBTlRTX0RJUiAvIGYnc3VibWlzc2lvbl97bn0uY3N2JykgZm9yIG4gaW4gZGljdC5mcm9ta2V5cyhbVkFSSUFOVCwgJ1YxJywgJ1YwJ10pXQogICAgY2hhaW4gKz0gWygncHVibGljIDAuNDY2IGZpbGUnLCBST09UIC8gJ3N1Ym1pc3Npb25fcHVibGljMDQ2Ni5jc3YnKSwgKCdiYXNlbGluZSBmaWxlJywgQkFTRUxJTkUpXQogICAgY2hvc2VuID0gTm9uZQogICAgZm9yIG5hbWUsIHBhdGggaW4gY2hhaW46CiAgICAgICAgaWYgbm90IHBhdGguaXNfZmlsZSgpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgcmVzY3VlID0gbmFtZSBpbiBSRVBPUlQgYW5kIFJFUE9SVFtuYW1lXS5nZXQoJ3Jlc2N1ZWQnLCAwKSA+IDAKICAgICAgICAgICAgaWYgcmVzY3VlOgogICAgICAgICAgICAgICAgY29uc2Vuc3VzLnZhbGlkYXRlKHBhdGgsIFNBTVBMRV9JRFMsIEJBU0VMSU5FLCBhbGxvd19uZXc9VHJ1ZSwgaWRlbnRpdHlfb2Y9aWRlbnRpdHlfbWFwKCkpCiAgICAgICAgICAgIHdlbGxfZm9ybWVkKHBhdGgsIHNhbWVfY2FuZGlkYXRlcz1ub3QgcmVzY3VlKQogICAgICAgICAgICBjaG9zZW4gPSAobmFtZSwgcGF0aCkKICAgICAgICAgICAgYnJlYWsKICAgICAgICBleGNlcHQgRXhjZXB0aW9uIGFzIGV4YzoKICAgICAgICAgICAgbm90ZShmJ3tuYW1lfSByZWplY3RlZC4nLCBmJ3t0eXBlKGV4YykuX19uYW1lX199OiB7c3RyKGV4YylbOjMwMF19JywgWUVMTE9XKQogICAgaWYgY2hvc2VuIGlzIE5vbmU6CiAgICAgICAgYXNzZXJ0IG5vdCBJU19SRVJVTiwgJ05vIHZhbGlkIGFuc3dlciBmaWxlIGluIHRoZSBzY29yaW5nIHJlcnVuJwogICAgICAgIGNob3NlbiA9ICgnc2FtcGxlIChmYXN0IGNvbW1pdCknLCBDT01QIC8gJ3NhbXBsZV9zdWJtaXNzaW9uLmNzdicpCiAgICBzaHV0aWwuY29weWZpbGUoY2hvc2VuWzFdLCBST09UIC8gJ3N1Ym1pc3Npb24uY3N2JykKICAgIFNUQUdFUy5hcHBlbmQoKCdDb25zZW5zdXMgYW5kIGNoZWNrcycsIHRpbWUudGltZSgpIC0gdDAsICdvaycpKQogICAgcmV0dXJuIGNob3NlblswXQoKCmRlZiBzaG93X3ZhcmlhbnRfYm9hcmQoKToKICAgIGlmIENPTlNFTlNVU19PSzoKICAgICAgICBib2FyZCA9IHBkLkRhdGFGcmFtZShbewogICAgICAgICAgICAnVmFyaWFudCc6IGssICdSdWxlJzogdlsnbGFiZWwnXSwgJ0xlYWRlciB3ZWlnaHQnOiBmInt2Wyd3X3RvcCddOi4yZn0iLAogICAgICAgICAgICAnUmFua3MgMtCy0ILigJwyNSB3ZWlnaHQnOiBmInt2Wyd3X21pZCddOi4yZn0iLCAnVGFpbCByZXNjdWUnOiB2WydyZXNjdWUnXSBvciAn0LLQguKAnCcsCiAgICAgICAgICAgICdSb3dzIHJlLW9yZGVyZWQnOiBmInt2WydjaGFuZ2VkX3Jvd3MnXTosfSIsICdSYW5rIDEgY2hhbmdlZCc6IGYie3ZbJ2NoYW5nZWRfdG9wMSddOix9IiwKICAgICAgICAgICAgJ1Jlc2N1ZWQnOiBmInt2WydyZXNjdWVkJ106LH0ifSBmb3IgaywgdiBpbiBSRVBPUlQuaXRlbXMoKV0pCiAgICAgICAgYm9hcmQuaW5kZXggPSBib2FyZC5WYXJpYW50CiAgICAgICAgdGFibGVfaHRtbChib2FyZCwgaGlnaGxpZ2h0PVNVQk1JVFRFRCwgbnVtZXJpYz1ib2FyZC5jb2x1bW5zWzI6XSkKICAgIHN1YiA9IHBkLnJlYWRfY3N2KFJPT1QgLyAnc3VibWlzc2lvbi5jc3YnLCBkdHlwZT1zdHIsIGtlZXBfZGVmYXVsdF9uYT1GYWxzZSkKICAgIHRpbGVzKFsoJ1N1Ym1pdHRlZCcsIFNVQk1JVFRFRCwgJ2NvcGllZCB0byBzdWJtaXNzaW9uLmNzdicpLAogICAgICAgICAgICgnUm93cycsIGYne2xlbihzdWIpOix9JywgJ29uZSBwZXIgbW9sZWN1bGUsIHNhbXBsZSBvcmRlcicpLAogICAgICAgICAgICgnQ2FuZGlkYXRlcyBwZXIgcm93JywgZid7c3ViLnNtaWxlcy5zdHIuY291bnQoIjsiKS5hZGQoMSkubWVkaWFuKCk6LjBmfScsICdtZWRpYW4sIGF0IG1vc3QgMjUnKSwKICAgICAgICAgICAoJ1NIQS0yNTYnLCBoYXNobGliLnNoYTI1NigoUk9PVCAvICdzdWJtaXNzaW9uLmNzdicpLnJlYWRfYnl0ZXMoKSkuaGV4ZGlnZXN0KClbOjEyXSArICfQstCCwqYnLCAnb2Ygc3VibWlzc2lvbi5jc3YnKV0p","sha256": "43ebebd1ac4f9d788d490ea21b92dfeda70f31402d48ac84a40dffb4f5262372","chars": 14413,"from_0480_cell": 12},"13": {"b64": "QlVORExFID0gbWF0ZXJpYWxpc2Vfc291cmNlcygpCgojIC0tLS0gcHJpdmF0ZS1tb2RlbCBzd2FwOiB1c2Ugb3VyIG93biBsb25nZXItdHJhaW5lZCBzcGVjdHJ1bSBtb2RlbCAtLS0tCmRlZiBfc3dhcF90b19vdXJzKGJhc2VfYnVuZGxlKToKICAgICIiIkZpbmQgb3VyIHByaXZhdGUgc2NvcmVyIGJ1bmRsZSBhbmQgdXNlIGl0IGFzIHRoZSBuZXVyYWwgc2NvcmVyLgoKICAgIEFjY2VwdHMgYW55IGF0dGFjaGVkIGRhdGEgc291cmNlIHRoYXQgY29udGFpbnMgZmluYWxfbW9kZWwucHQgKyBjb25maWdfdXNlZC5qc29uCiAgICAod29ya3MgZm9yIGEgS2FnZ2xlIGRhdGFzZXQgb3IgZm9yIGEga2VybmVsIG91dHB1dCksIHdoaWxlIGlnbm9yaW5nIHRoZSBwdWJsaWMKICAgIGtpdCBidW5kbGUgYW5kIHRoZSBzdGFnZWQgY29weSBvZiBpdC4KICAgICIiIgogICAgaW1wb3J0IHNodXRpbCBhcyBfcwogICAgZnJvbSBwYXRobGliIGltcG9ydCBQYXRoIGFzIF9QCiAgICBfaGl0cyA9IFtdCiAgICBmb3IgX3AgaW4gX1AoJy9rYWdnbGUvaW5wdXQnKS5yZ2xvYignZmluYWxfbW9kZWwucHQnKToKICAgICAgICBfcGFyID0gX3AucGFyZW50CiAgICAgICAgaWYgJ2Nhc21pLXNwZWN0cnVtLW1vZGVsLXYxJyBpbiBzdHIoX3ApIG9yICdraXRfc3RhZ2VkJyBpbiBzdHIoX3ApOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGlmIChfcGFyIC8gJ2NvbmZpZ191c2VkLmpzb24nKS5pc19maWxlKCkgb3IgJ2Nhc21pX3NwZWN0cnVtX21vZGVsX291cnMnIGluIHN0cihfcCkgb3IgJ3Njb3Jlci12Mi1tb2RlbCcgaW4gc3RyKF9wKToKICAgICAgICAgICAgX2hpdHMuYXBwZW5kKF9wKQogICAgaWYgbm90IF9oaXRzOgogICAgICAgIHByaW50KCdPVVJTOiBwcml2YXRlIG1vZGVsIG5vdCBmb3VuZCB1bmRlciAva2FnZ2xlL2lucHV0LCBrZWVwaW5nIHRoZSBwdWJsaWMgYnVuZGxlJykKICAgICAgICByZXR1cm4gYmFzZV9idW5kbGUKICAgIF9zcmMgPSBfaGl0c1swXS5wYXJlbnQKICAgIF9kc3QgPSBfUCgnL2thZ2dsZS93b3JraW5nL291cnNfYnVuZGxlJyk7IF9kc3QubWtkaXIocGFyZW50cz1UcnVlLCBleGlzdF9vaz1UcnVlKQogICAgX3MuY29weTIoX1AoYmFzZV9idW5kbGUpIC8gJ21vZGVsLnB5JywgX2RzdCAvICdtb2RlbC5weScpCiAgICBfcy5jb3B5MihfUChiYXNlX2J1bmRsZSkgLyAnZmVhdHVyZXMucHknLCBfZHN0IC8gJ2ZlYXR1cmVzLnB5JykKICAgIF9jZmcgPSBfc3JjIC8gJ2NvbmZpZ191c2VkLmpzb24nCiAgICBpZiBfY2ZnLmlzX2ZpbGUoKToKICAgICAgICBfcy5jb3B5MihfY2ZnLCBfZHN0IC8gJ2NvbmZpZ191c2VkLmpzb24nKQogICAgX3MuY29weTIoX1AoYmFzZV9idW5kbGUpIC8gJ2NvbmZpZy5qc29uJywgX2RzdCAvICdjb25maWcuanNvbicpCiAgICBfcy5jb3B5Mihfc3JjIC8gJ2ZpbmFsX21vZGVsLnB0JywgX2RzdCAvICdmaW5hbF9tb2RlbC5wdCcpCiAgICBwcmludCgnT1VSUyBCVU5ETEUgUkVBRFk6Jywgc29ydGVkKHAubmFtZSBmb3IgcCBpbiBfZHN0Lml0ZXJkaXIoKSksICdmcm9tJywgX3NyYykKICAgIHJldHVybiBzdHIoX2RzdCkKCgpQVUJfQlVORExFID0gQlVORExFCk9VUlNfQlVORExFID0gX3N3YXBfdG9fb3VycyhQVUJfQlVORExFKQpCVU5ETEUgPSBPVVJTX0JVTkRMRQpQSVBFTElORV9ET05FID0gcnVuX3B1YmxpY19waXBlbGluZSgpCmlmIG5vdCBQSVBFTElORV9ET05FIGFuZCBub3QgSVNfUkVSVU4gYW5kIENPTU1JVF9NT0RFID09ICdmYXN0JzoKICAgIHNodXRpbC5jb3B5ZmlsZShDT01QIC8gJ3NhbXBsZV9zdWJtaXNzaW9uLmNzdicsIFJPT1QgLyAnc3VibWlzc2lvbi5jc3YnKQogICAgcmFpc2UgU3lzdGVtRXhpdCgnZmFzdCBjb21taXQ6IHNhbXBsZSBmaWxlIHdyaXR0ZW4sIHRoZSBzY29yaW5nIHJlcnVuIHJ1bnMgZXZlcnkgc3RhZ2UnKQppZiBub3QgUElQRUxJTkVfRE9ORToKICAgIHJhaXNlIFJ1bnRpbWVFcnJvcignQSByZWFsIGJhc2VsaW5lIHJ1biBpcyByZXF1aXJlZDsgbm8gcGxhY2Vob2xkZXItb25seSBzdWJtaXNzaW9uJykKQlVORExFID0gUFVCX0JVTkRMRQpORVVSQUxfT0sgPSBzY29yZV9maW5hbF9saXN0cygpCnNodXRpbC5jb3B5ZmlsZShST09UIC8gJ25ldXJhbF9jYW5kaWRhdGVfZmVhdHVyZXMucGFycXVldCcsIFJPT1QgLyAnbmV1cmFsX3B1YmxpYy5wYXJxdWV0JykKQlVORExFID0gT1VSU19CVU5ETEUKaWYgc2NvcmVfZmluYWxfbGlzdHMoKToKICAgIHNodXRpbC5jb3B5ZmlsZShST09UIC8gJ25ldXJhbF9jYW5kaWRhdGVfZmVhdHVyZXMucGFycXVldCcsIFJPT1QgLyAnbmV1cmFsX291cnMucGFycXVldCcpCiAgICBpbXBvcnQgcGFuZGFzIGFzIF9wZAogICAgX2EgPSBfcGQucmVhZF9wYXJxdWV0KFJPT1QgLyAnbmV1cmFsX3B1YmxpYy5wYXJxdWV0Jykuc2V0X2luZGV4KFsnbW9sZWN1bGVfaWQnLCAnc21pbGVzJ10pCiAgICBfYiA9IF9wZC5yZWFkX3BhcnF1ZXQoUk9PVCAvICduZXVyYWxfb3Vycy5wYXJxdWV0Jykuc2V0X2luZGV4KFsnbW9sZWN1bGVfaWQnLCAnc21pbGVzJ10pLnJlaW5kZXgoX2EuaW5kZXgpCiAgICBkZWYgX3ooX3MpOgogICAgICAgIF9nID0gX3MuZ3JvdXBieShsZXZlbD0wKQogICAgICAgIHJldHVybiAoX3MgLSBfZy50cmFuc2Zvcm0oJ21lYW4nKSkgLyBfZy50cmFuc2Zvcm0obGFtYmRhIHg6IHguc3RkKGRkb2Y9MCkpLmNsaXAobG93ZXI9MWUtNikKICAgIF9hWyduZXVyYWxfc2NvcmUnXSA9IDAuNSAqIF96KF9hWyduZXVyYWxfc2NvcmUnXS5maWxsbmEoMC4wKSkgKyAwLjUgKiBfeihfYlsnbmV1cmFsX3Njb3JlJ10uZmlsbG5hKDAuMCkpCiAgICBfYVsnbmV1cmFsX2NvcyddID0gMC41ICogX2FbJ25ldXJhbF9jb3MnXSArIDAuNSAqIF9iWyduZXVyYWxfY29zJ10uZmlsbG5hKDAuMCkKICAgIF9hWyduZXVyYWxfZnAnXSA9IDAuNSAqIF9hWyduZXVyYWxfZnAnXSArIDAuNSAqIF9iWyduZXVyYWxfZnAnXS5maWxsbmEoMC4wKQogICAgX2FbJ25ldXJhbF9zdGQnXSA9IDAuNSAqIF9hWyduZXVyYWxfc3RkJ10gKyAwLjUgKiBfYlsnbmV1cmFsX3N0ZCddLmZpbGxuYSgwLjApCiAgICBfYVsnbmV1cmFsX29rJ10gPSBfYVsnbmV1cmFsX29rJ10uYXN0eXBlKGJvb2wpICYgX2JbJ25ldXJhbF9vayddLmZpbGxuYShGYWxzZSkuYXN0eXBlKGJvb2wpCiAgICBfYS5yZXNldF9pbmRleCgpLnRvX3BhcnF1ZXQoUk9PVCAvICduZXVyYWxfY2FuZGlkYXRlX2ZlYXR1cmVzLnBhcnF1ZXQnLCBpbmRleD1GYWxzZSkKICAgIHByaW50KCdFTlNFTUJMRSBuZXVyYWwgPSAwLjUqeihwdWJsaWMpICsgMC41Knoob3VycyknLCBmbHVzaD1UcnVlKQpCVU5ETEUgPSBPVVJTX0JVTkRMRQppZiBub3QgTkVVUkFMX09LOgogICAgcmFpc2UgUnVudGltZUVycm9yKCdUaGUgMC40NjggVjIgbmV1cmFsIGNoZWNrcG9pbnQgaXMgcmVxdWlyZWQ7IHJlZnVzaW5nIHNpbGVudCAwLjQ2NSBmYWxsYmFjaycpCk9VVFNJREVSU19PSyA9IHNjb3JlX291dHNpZGVfY2FuZGlkYXRlcyhuZWVkZWQ9VHJ1ZSkKQ09OU0VOU1VTX09LLCBSRVBPUlQsIE1PVkVTID0gYnVpbGRfY29uc2Vuc3VzKCkKaWYgbm90IENPTlNFTlNVU19PSzoKICAgIHJhaXNlIFJ1bnRpbWVFcnJvcignVW5hYmxlIHRvIHJlcHJvZHVjZSB0aGUgVjIgY29udHJvbCcpClNVQk1JVFRFRCA9IGNob29zZV9hbmRfc3VibWl0KCkKaWYgU1VCTUlUVEVEICE9IFZBUklBTlQ6CiAgICByYWlzZSBSdW50aW1lRXJyb3IoZidFeHBlY3RlZCB7VkFSSUFOVH0sIGdvdCB7U1VCTUlUVEVEfScpCnNodXRpbC5jb3B5MihST09ULydzdWJtaXNzaW9uLmNzdicsIFJPT1QvJ3N1Ym1pc3Npb25fY29udHJvbF9WMi5jc3YnKQpwcmludCgnRXhhY3QgVjIgY29udHJvbDonLCBoYXNobGliLnNoYTI1NigoUk9PVC8nc3VibWlzc2lvbl9jb250cm9sX1YyLmNzdicpLnJlYWRfYnl0ZXMoKSkuaGV4ZGlnZXN0KClbOjE2XSkK","sha256": "43202d71bcede058392ecaa84c6503fd30aad213f6ca37c1323bf0f81b6a1d93","chars": 3930,"from_0480_cell": 14}}''')
CHART_CELLS = (6, 7, 19)          # indices del 0.479: solo graficos; R10 verifico que omitirlas no altera predicciones
COMP_CELL = 4                     # celda que resuelve COMP
MODULES_CELL = 10                 # celda que define MODULES
NEURAL_RRF_WEIGHT = 0.25
NEURAL_RRF_OFFSET = 3.0


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def find_payload():
    for cand in Path('/kaggle/input').rglob('public_0479.ipynb'):
        if sha(cand) == PUBLIC_SHA256:
            return cand
    raise RuntimeError('No se encontro public_0479.ipynb con el sha256 fijado')


def find_competition():
    for base in (Path('/kaggle/input'), Path('/kaggle/input/competitions')):
        if not base.exists():
            continue
        for d in base.iterdir():
            if (d / 'test.parquet').exists() and (d / 'sample_submission.csv').exists() and (d / 'train.parquet').exists():
                return d
    raise RuntimeError('Competencia no montada')


def patched_notebook(path):
    """0.479 fijado + las dos celdas del 0.480, cada una comprobada por sha256."""
    nb = json.loads(path.read_text(encoding='utf-8'))
    applied = []
    for key, spec in sorted(PATCH.items(), key=lambda kv: int(kv[0])):
        i = int(key)
        assert nb['cells'][i]['cell_type'] == 'code', i
        payload = base64.b64decode(spec['b64'])
        got = hashlib.sha256(payload).hexdigest()
        assert got == spec['sha256'], (i, got, spec['sha256'])
        before = hashlib.sha256(''.join(nb['cells'][i]['source']).encode('utf-8')).hexdigest()
        nb['cells'][i]['source'] = payload.decode('utf-8')
        applied.append(dict(cell=i, from_0480_cell=spec['from_0480_cell'], chars=spec['chars'],
                            sha256_before=before, sha256_after=got))
    return nb, applied


def patched_runner(original):
    """Unico parche nuestro: volcar el contexto de candidatas junto a la exportacion de evidencia."""
    needle = "    export(scope,root)"
    addition = """    export(scope,root)
    pools={}
    for mid in sorted(scope['te'].molecule_id.astype(str).unique()):
        values=list(scope['BASE'].get(mid,([],[],0.))[0])
        values+=list(scope.get('PREFUSION_LISTS',{}).get(mid,[]))
        values+=list(scope.get('ENG',{}).get(mid,{}).get('smiles',[]))
        values+=list(scope.get('PC',{}).get(mid,{}).get('pc',[]))
        pools[mid]=list(dict.fromkeys(values))[:500]
    (root/'candidate_context.json').write_text(json.dumps(pools))
"""
    assert original.count(needle) == 1, 'runner.py no tiene el punto de exportacion esperado'
    result = original.replace(needle, addition.rstrip())
    result = result.replace("source_adaptations=[]", "source_adaptations=['export label-free candidate context']")
    compile(result, 'patched_runner.py', 'exec')
    return result


def run_public_notebook(notebook, competition):
    scope = {'__name__': 'public_base_0480_ensemble'}
    adaptations = []
    stopped = None
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        if i in CHART_CELLS:
            continue
        source = ''.join(cell['source'])
        print('PB480 CELL', i, 'START', flush=True)
        try:
            exec(compile(source, f'public_0480_cell_{i}', 'exec'), scope)
        except SystemExit as exc:
            # El notebook sale asi en su modo rapido de muestra; no es un fallo.
            stopped = dict(cell=i, reason=str(exc))
            print('PB480 CELL', i, 'SystemExit:', str(exc)[:300], flush=True)
            break
        if i == COMP_CELL:
            seen = Path(str(scope['COMP']))
            assert (seen / 'test.parquet').exists() and (seen / 'sample_submission.csv').exists(), str(seen)
            if seen.resolve() != competition.resolve():
                print('PB480 AVISO: el notebook resolvio otra ruta de competencia', seen, 'vs', competition, flush=True)
            scope['display'] = lambda *a, **k: None
            scope['tiles'] = lambda *a, **k: None
            scope['note'] = lambda title, text, *a, **k: print('NOTE', title, str(text)[:300], flush=True)
        if i == MODULES_CELL:
            prior = scope['MODULES']['runner.py']
            modified = patched_runner(prior)
            scope['MODULES']['runner.py'] = modified
            scope['MODULE_SHA256']['runner.py'] = hashlib.sha256(modified.encode()).hexdigest()
            adaptations.append(dict(cell=i, change='candidate context export only',
                                    old_sha256=hashlib.sha256(prior.encode()).hexdigest(),
                                    new_sha256=scope['MODULE_SHA256']['runner.py']))
        print('PB480 CELL', i, 'DONE', round(time.time() - START, 1), flush=True)
    full = bool(scope.get('IS_RERUN'))
    flags = {f: bool(scope.get(f)) for f in ('IS_RERUN', 'PIPELINE_DONE', 'NEURAL_OK', 'CONSENSUS_OK')}
    if full and stopped is None:
        for flag, value in flags.items():
            assert value, 'Bandera del notebook en falso en corrida completa: ' + flag
    else:
        print('PB480 MODO MUESTRA o salida temprana:', json.dumps(flags), json.dumps(stopped), flush=True)
    return scope, adaptations, full, flags, stopped


def ensemble_evidence():
    """El promedio de los dos scorers solo ocurrio si aparecieron ambos artefactos."""
    bundle = ROOT / 'ours_bundle' / 'final_model.pt'
    ours = ROOT / 'neural_ours.parquet'
    public = ROOT / 'neural_public.parquet'
    out = dict(second_bundle_staged=bundle.exists(), neural_ours_written=ours.exists(),
               neural_public_written=public.exists())
    out['ensemble_applied'] = all(out.values())
    if bundle.exists():
        out['second_bundle_sha256'] = sha(bundle)
        out['second_bundle_bytes'] = bundle.stat().st_size
    return out


def validate(csv_path, sample):
    import pandas as pd
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert list(frame.columns) == ['molecule_id', 'smiles'], frame.columns.tolist()
    assert frame.molecule_id.is_unique and set(frame.molecule_id) == set(sample.molecule_id)
    assert len(frame) == len(sample)
    counts = []
    for mid, text in frame.itertuples(index=False):
        parts = [p for p in text.split(';') if p]
        assert text and len(parts) == len(text.split(';')), 'candidata vacia en ' + mid
        assert len(parts) <= 25 and len(set(parts)) == len(parts), 'duplicado exacto o >25 en ' + mid
        counts.append(len(parts))
    return dict(rows=len(frame), min_candidates=min(counts), median_candidates=sorted(counts)[len(counts) // 2],
                max_candidates=max(counts), sha256=sha(csv_path))


def write_variants(root, sample, metric_key_module):
    import numpy as np, pandas as pd
    sys.path.insert(0, str(metric_key_module.parent))
    from metric_key import metric_key
    report = {}
    base = pd.read_csv(root / 'base_stack.csv', dtype=str, keep_default_na=False)
    lists = {r.molecule_id: r.smiles.split(';') for r in base.itertuples(index=False)}
    pools = json.loads((root / 'candidate_context.json').read_text()) if (root / 'candidate_context.json').exists() else {}
    evidence = next(root.rglob('neural_candidate_features.parquet'), None)
    if evidence is not None:
        f = pd.read_parquet(evidence)
        rows = []
        for mid in base.molecule_id:
            g = f[f.molecule_id == mid].sort_values('baseline_rank', kind='stable')
            active = len(g) > 0 and bool(g.processed.iloc[0]) and bool(g.neural_ok.all()) \
                and np.isfinite(g.neural_score.to_numpy(float)).all()
            if not active:
                rows.append((mid, ';'.join(lists[mid])))
                continue
            n = len(g)
            baseline = np.arange(1, n + 1)
            nr = np.empty(n, int)
            nr[np.argsort(-g.neural_score.to_numpy(float), kind='stable')] = baseline
            fused = np.argsort(-(1 / (NEURAL_RRF_OFFSET + baseline) + NEURAL_RRF_WEIGHT / (NEURAL_RRF_OFFSET + nr)), kind='stable')
            smiles = g.smiles.iloc[fused].tolist()
            assert sorted(smiles) == sorted(g.smiles.tolist())
            rows.append((mid, ';'.join(smiles)))
        pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(root / 'variant_v1.csv', index=False)
        report['variant_v1'] = validate(root / 'variant_v1.csv', sample)
        report['variant_v1']['note'] = ('orden del congelado + RRF del scorer ENSAMBLADO con peso 0.25; '
                                        'no validada en el test, no promovida')
    else:
        report['variant_v1'] = dict(skipped='no se encontro neural_candidate_features.parquet')
    keys = {}
    if evidence is not None and 'metric_key' in f.columns:
        keys.update({s: k for s, k in zip(f.smiles, f.metric_key) if isinstance(k, str) and len(k) == 14})
    report['keys_from_notebook_export'] = len(keys)

    def key_of(smi):
        if smi not in keys:
            keys[smi] = metric_key(smi)
        return keys[smi]

    for name in ('base_stack', 'variant_v1'):
        src = root / f'{name}.csv'
        if not src.exists():
            continue
        frame = pd.read_csv(src, dtype=str, keep_default_na=False)
        rows = []; recovered = 0; touched = 0
        for mid, text in frame.itertuples(index=False):
            original = text.split(';')
            seen = set(); kept = []
            for s in original:
                k = key_of(s)
                if k is not None and k in seen:
                    continue
                if k is not None:
                    seen.add(k)
                kept.append(s)
            if len(kept) < len(original):
                touched += 1
                for s in pools.get(mid, []):
                    if len(kept) >= len(original):
                        break
                    k = key_of(s)
                    if s in kept or (k is not None and k in seen):
                        continue
                    kept.append(s)
                    if k is not None:
                        seen.add(k)
                    recovered += 1
            rows.append((mid, ';'.join(kept)))
        pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(root / f'{name}_keydedup.csv', index=False)
        report[f'{name}_keydedup'] = validate(root / f'{name}_keydedup.csv', sample)
        report[f'{name}_keydedup'].update(lists_with_duplicate_keys=touched, slots_refilled=recovered)
    return report


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    import pandas as pd
    pinned = find_payload()
    competition = find_competition()
    metric_key_module = next(p for p in Path('/kaggle/input').rglob('metric_key.py'))
    sample = pd.read_csv(competition / 'sample_submission.csv', dtype=str, keep_default_na=False)
    notebook, patch_applied = patched_notebook(pinned)
    identity = dict(experiment='PUBLIC-BASE-0480-ENSEMBLE', started_unix=START,
                    pinned_0479=str(pinned), pinned_0479_sha256=PUBLIC_SHA256,
                    reference_0480_sha256=SOURCE_0480_SHA256, patched_cells=patch_applied,
                    competition=str(competition), molecules=len(sample),
                    metric_key_sha256=sha(metric_key_module), kernel_sha256=sha(Path(__file__)),
                    second_scorer='bgunshui/casmi26-scorer-train-public (kit publico de sanpier, solo train.parquet oficial, external_paths vacio, 80 epocas)',
                    training=False, internet=False, reserves_touched=False)
    (ROOT / 'pb480_identity.json').write_text(json.dumps(identity, indent=2))
    print('PB480 IDENTITY', json.dumps(identity)[:2000], flush=True)
    try:
        scope, adaptations, full_run, flags, stopped = run_public_notebook(notebook, competition)
        checks = dict(notebook_flags=flags, full_run=full_run, early_exit=stopped,
                      ensemble=ensemble_evidence())
        assert (ROOT / 'submission.csv').exists(), 'El notebook no escribio submission.csv'
        shutil.copyfile(ROOT / 'submission.csv', ROOT / 'base_stack.csv')
        if full_run and stopped is None:
            checks['base_stack'] = validate(ROOT / 'base_stack.csv', sample)
            assert checks['ensemble']['ensemble_applied'], \
                'El segundo scorer no se aplico: esta corrida equivale al 0.479, no se debe enviar'
        else:
            rows = pd.read_csv(ROOT / 'base_stack.csv', dtype=str, keep_default_na=False)
            checks['base_stack'] = dict(sample_mode=True, rows=len(rows), sha256=sha(ROOT / 'base_stack.csv'),
                                        note='muestra del notebook: no se comprueban contratos ni se promueve nada')
        context = ROOT / 'candidate_context.json'
        if context.exists():
            pools = json.loads(context.read_text())
            sizes = sorted(len(v) for v in pools.values())
            checks['candidate_context'] = dict(molecules=len(pools), min=sizes[0] if sizes else 0,
                                               median=sizes[len(sizes) // 2] if sizes else 0,
                                               max=sizes[-1] if sizes else 0, sha256=sha(context))
        try:
            if full_run and stopped is None:
                checks.update(write_variants(ROOT, sample, metric_key_module))
            else:
                checks['variants'] = 'omitidas en modo muestra'
        except BaseException as exc:
            checks['variants_error'] = repr(exc)
            checks['variants_traceback'] = traceback.format_exc()
            print('PB480 AVISO: variantes no generadas:', repr(exc), flush=True)
        receipt = json.loads((ROOT / 'execution_receipt.json').read_text()) if (ROOT / 'execution_receipt.json').exists() else {}
        result = dict(status='COMPLETE' if (full_run and stopped is None) else 'COMPLETE_SAMPLE_MODE',
                      identity=identity, adaptations=adaptations, checks=checks, public_receipt=receipt,
                      elapsed_seconds=round(time.time() - START, 1),
                      final_submission='base_stack (lista publicada del notebook 0.480, sin promover variantes)')
        (ROOT / 'pb480_result.json').write_text(json.dumps(result, indent=2, default=str))
        print('PB480 COMPLETE', json.dumps(result, default=str)[:4000], flush=True)
    except BaseException as exc:
        (ROOT / 'pb480_error.json').write_text(json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2))
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
