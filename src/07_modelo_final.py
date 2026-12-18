"""Paso 7: modelo final. La validación anidada estima el procedimiento; aquí se ajusta."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from comun import PLIEGUES, RESULTADOS, SEMILLA, X_COLS, cargar, modelos

X, y = cargar()
modelo, malla = modelos()["Regresión logística"]
cv = StratifiedKFold(PLIEGUES, shuffle=True, random_state=SEMILLA)
busqueda = GridSearchCV(modelo, malla, cv=cv, scoring="roc_auc").fit(X, y)

print("Hiperparámetros elegidos con todos los datos:", busqueda.best_params_)
coef = pd.Series(busqueda.best_estimator_["m"].coef_[0], index=X_COLS).round(2)
print(coef)
coef.to_csv(RESULTADOS / "coeficientes_finales.csv", header=["coeficiente"])
