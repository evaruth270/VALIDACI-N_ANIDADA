"""Paso 1: descarga la Sumaria de la ENAHO 2024 (módulo 34) desde el INEI."""
import urllib.request, zipfile
from comun import CRUDOS

URL = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/966-Modulo34.zip"
destino = CRUDOS / "966-Modulo34.zip"

if not destino.exists():
    print("Descargando (unos 16 MB)...")
    pedido = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido) as r:
        destino.write_bytes(r.read())

with zipfile.ZipFile(destino) as z:
    z.extractall(CRUDOS)
print("Listo:", [p.name for p in CRUDOS.rglob("*.dta")])
