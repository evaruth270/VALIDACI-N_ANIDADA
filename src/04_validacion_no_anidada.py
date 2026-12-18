"""Paso 4: validación cruzada de UN solo ciclo (elige y califica con los mismos datos)."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from comun import METRICA, PLIEGUES, RESULTADOS, SEMILLA, cargar, modelos

X, y = cargar()
cv = StratifiedKFold(PLIEGUES, shuffle=True, random_state=SEMILLA)

filas = []
for nombre, (modelo, malla) in modelos().items():
    busqueda = GridSearchCV(modelo, malla, cv=cv, scoring=METRICA, n_jobs=-1).fit(X, y)
    filas.append({"modelo": nombre,
                  "combinaciones": len(busqueda.cv_results_["params"]),
                  "mejores_parametros": busqueda.best_params_,
                  "AUC_no_anidada": busqueda.best_score_})
tabla = pd.DataFrame(filas)
print(tabla.round(4).to_string(index=False))
tabla.to_csv(RESULTADOS / "no_anidada.csv", index=False)
