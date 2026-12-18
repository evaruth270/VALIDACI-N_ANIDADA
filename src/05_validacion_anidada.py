"""Paso 5: validación cruzada ANIDADA a mano, para ver qué ocurre en cada pliegue."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from comun import PLIEGUES, RESULTADOS, SEMILLA, cargar, modelos

X, y = cargar()
externo = StratifiedKFold(PLIEGUES, shuffle=True, random_state=SEMILLA)
interno = StratifiedKFold(PLIEGUES, shuffle=True, random_state=SEMILLA + 1)

filas = []
for nombre, (modelo, malla) in modelos().items():
    print(f"--- {nombre} ---")
    for i, (ent, prueba) in enumerate(externo.split(X, y), start=1):
        # Ciclo interno: SOLO con los datos de entrenamiento externos
        busqueda = GridSearchCV(modelo, malla, cv=interno, scoring="roc_auc", n_jobs=-1)
        busqueda.fit(X.iloc[ent], y.iloc[ent])
        # Ciclo externo: califica con el pliegue que el ciclo interno nunca vio
        auc = roc_auc_score(y.iloc[prueba],
                            busqueda.predict_proba(X.iloc[prueba])[:, 1])
        filas.append({"modelo": nombre, "pliegue_externo": i,
                      "mejores_parametros": busqueda.best_params_,
                      "AUC_interno": busqueda.best_score_, "AUC_externo": auc})
        print(f"Pliegue {i}: elige {busqueda.best_params_} | "
              f"interno {busqueda.best_score_:.3f} | externo {auc:.3f}")
    print(f"Promedio externo: {np.mean([f['AUC_externo'] for f in filas if f['modelo'] == nombre]):.3f}\n")

pd.DataFrame(filas).to_csv(RESULTADOS / "anidada_pliegues.csv", index=False)
