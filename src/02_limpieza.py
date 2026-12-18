"""Paso 2: filtra Puno, crea las variables y guarda un CSV."""
import numpy as np
import pandas as pd
from comun import CRUDOS, PROCESADOS

archivos = [p for p in CRUDOS.rglob("*.dta")
            if "sumaria" in p.name.lower() and "12g" not in p.name.lower()]
df = pd.read_stata(sorted(archivos, key=lambda p: len(p.name))[0], convert_categoricals=False)
df.columns = df.columns.str.lower()

puno = df[df["ubigeo"].astype(str).str.zfill(6).str[:2] == "21"].copy()

puno["pobre"] = puno["pobreza"].isin([1, 2]).astype(int)          # 1 extremo, 2 pobre
ingreso_pc = puno["inghog1d"] / (12 * puno["mieperho"])           # soles al mes por persona
puno["log_ingreso_pc"] = np.log(ingreso_pc.clip(lower=1))
puno["miembros"] = puno["mieperho"]
puno["perceptores"] = puno["percepho"]
puno["rural"] = (puno["estrato"] >= 6).astype(int)
puno["selva"] = (puno["dominio"] == 7).astype(int)

cols = ["conglome", "vivienda", "hogar", "pobre", "log_ingreso_pc", "miembros",
        "perceptores", "rural", "selva", "factor07"]
limpio = puno[cols].dropna()
limpio.to_csv(PROCESADOS / "puno_2024.csv", index=False)
print("Hogares de Puno:", len(limpio))
print("Conglomerados:", limpio["conglome"].nunique())
