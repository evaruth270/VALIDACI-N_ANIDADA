"""Paso 6: ¿cuánto se equivoca la validación de un solo ciclo? (se repite con 5 semillas)"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from comun import METRICA, PLIEGUES, RESULTADOS, SEMILLA, cargar, modelos

X, y = cargar()
REPETICIONES = 5

filas = []
for nombre, (modelo, malla) in modelos().items():
    for r in range(REPETICIONES):
        interno = StratifiedKFold(PLIEGUES, shuffle=True, random_state=SEMILLA + r)
        externo = StratifiedKFold(PLIEGUES, shuffle=True, random_state=100 + r)
        busqueda = GridSearchCV(modelo, malla, cv=interno, scoring=METRICA, n_jobs=-1)
        no_anidada = busqueda.fit(X, y).best_score_
        anidada = cross_val_score(busqueda, X, y, cv=externo, scoring=METRICA).mean()
        filas.append({"modelo": nombre, "repeticion": r + 1,
                      "no_anidada": no_anidada, "anidada": anidada,
                      "optimismo": no_anidada - anidada})
    print(f"Listo: {nombre}")

detalle = pd.DataFrame(filas)
resumen = detalle.groupby("modelo", sort=False).agg(
    AUC_no_anidada=("no_anidada", "mean"), AUC_anidada=("anidada", "mean"),
    optimismo=("optimismo", "mean"), desv_anidada=("anidada", "std")).round(4)
resumen = resumen.sort_values("AUC_anidada", ascending=False)
print(resumen.to_string())
resumen.to_csv(RESULTADOS / "comparacion_anidada.csv")
detalle.to_csv(RESULTADOS / "comparacion_anidada_detalle.csv", index=False)

x = np.arange(len(resumen)); ancho = 0.38
plt.figure(figsize=(8, 4.5))
plt.bar(x - ancho / 2, resumen["AUC_no_anidada"], ancho, label="Un solo ciclo (optimista)")
plt.bar(x + ancho / 2, resumen["AUC_anidada"], ancho, label="Validación anidada")
plt.xticks(x, resumen.index, rotation=15)
plt.ylim(resumen[["AUC_no_anidada", "AUC_anidada"]].min().min() - 0.03,
         resumen[["AUC_no_anidada", "AUC_anidada"]].max().max() + 0.02)
plt.ylabel("AUC (promedio de 5 repeticiones)")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTADOS / "anidada_vs_no_anidada.png", dpi=150)
