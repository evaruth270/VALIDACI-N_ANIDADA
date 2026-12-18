"""Paso 3: exploración de los datos."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from comun import PROCESADOS, RESULTADOS

df = pd.read_csv(PROCESADOS / "puno_2024.csv")
peso = df["factor07"] * df["miembros"]   # personas que representa cada hogar

print("Hogares:", len(df))
print(f"Hogares pobres en la muestra: {df['pobre'].mean():.1%}")
print(f"Pobreza en personas (ponderada): {np.average(df['pobre'], weights=peso):.1%}")
print(df.groupby("pobre")[["log_ingreso_pc", "miembros", "perceptores", "rural"]].mean().round(2))

fig, ejes = plt.subplots(1, 2, figsize=(10, 4))
for valor, nombre in [(0, "No pobre"), (1, "Pobre")]:
    ejes[0].hist(df.loc[df["pobre"] == valor, "log_ingreso_pc"], bins=30, alpha=0.6, label=nombre)
ejes[0].set(title="Ingreso por persona (log)", ylabel="Hogares")
ejes[0].legend()
df.groupby("rural")["pobre"].mean().rename({0: "Urbano", 1: "Rural"}).plot.bar(ax=ejes[1], rot=0)
ejes[1].set(title="Proporción de hogares pobres", xlabel="")
plt.tight_layout()
plt.savefig(RESULTADOS / "exploracion.png", dpi=150)
