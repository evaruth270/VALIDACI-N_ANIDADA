"""Rutas, modelos y mallas de hiperparámetros que usan todos los scripts."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RAIZ = Path(__file__).resolve().parents[1]
CRUDOS = RAIZ / "datos" / "crudos"
PROCESADOS = RAIZ / "datos" / "procesados"
RESULTADOS = RAIZ / "resultados"
for carpeta in (CRUDOS, PROCESADOS, RESULTADOS):
    carpeta.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
X_COLS = ["log_ingreso_pc", "miembros", "perceptores", "rural", "selva"]
PLIEGUES = 5          # pliegues del ciclo externo y del interno
METRICA = "roc_auc"


def cargar():
    df = pd.read_csv(PROCESADOS / "puno_2024.csv")
    return df[X_COLS], df["pobre"]


def modelos():
    """Cada modelo con su malla de hiperparámetros a probar (ciclo interno)."""
    return {
        "Regresión logística": (
            Pipeline([("esc", StandardScaler()),
                      ("m", LogisticRegression(max_iter=1000))]),
            {"m__C": [0.01, 0.1, 1, 10]}),
        "KNN": (
            Pipeline([("esc", StandardScaler()), ("m", KNeighborsClassifier())]),
            {"m__n_neighbors": [1, 5, 11, 19, 31, 51]}),
        "Árbol de decisión": (
            DecisionTreeClassifier(random_state=SEMILLA),
            {"max_depth": [2, 3, 4, 6, 8, None],
             "min_samples_leaf": [1, 5, 10]}),
        "Bosque aleatorio": (
            RandomForestClassifier(n_estimators=200, random_state=SEMILLA),
            {"max_depth": [3, 6, None], "min_samples_leaf": [5, 10]}),
    }
