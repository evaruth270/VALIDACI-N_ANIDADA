# Validación cruzada anidada: pobreza de los hogares de Puno (ENAHO 2024)

**Curso:** Ciencia de Datos I (recuperación)
**Estudiante:** Mamani Josec, Eva Ruth (código 200148)

## Problema
Al elegir hiperparámetros con validación cruzada y reportar esa misma nota, el resultado sale optimista.
¿Cuánto cambia la estimación si se usa validación cruzada anidada?

## Datos
INEI, ENAHO 2024, módulo 34 (Sumaria): 1123 hogares de Puno.
Variable objetivo: `pobre`. Predictoras: ingreso por persona (log), miembros, perceptores, rural y selva.
No se usa el gasto del hogar, porque con él se define la pobreza (fuga de datos).

## Reproducción
Requiere Python 3.10 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux o macOS
pip install -r requirements.txt
python src/01_descarga.py
python src/02_limpieza.py
python src/03_exploracion.py
python src/04_validacion_no_anidada.py
python src/05_validacion_anidada.py
python src/06_comparacion_anidada.py
python src/07_modelo_final.py
```

## Resultados
1123 hogares de Puno. Métrica: AUC. Ciclo externo e interno de 5 pliegues estratificados; promedio de 5 repeticiones.

| Modelo | AUC un ciclo | AUC anidada | Optimismo |
|---|---|---|---|
| Regresión logística | 0.7566 | 0.7574 | -0.0008 |
| Bosque aleatorio | 0.7559 | 0.7553 | 0.0005 |
| KNN | 0.7458 | 0.7474 | -0.0016 |
| Árbol de decisión | 0.7325 | 0.7292 | 0.0033 |

![Un ciclo vs anidada](resultados/anidada_vs_no_anidada.png)

## Interpretación
- La diferencia entre un ciclo y validación anidada es muy pequeña (de -0.0016 a 0.0033 de AUC): las mallas son chicas (4 a 18 combinaciones) y hay solo 5 variables. El sesgo crece con mallas grandes.
- Los hiperparámetros elegidos cambian entre pliegues y el AUC externo varía de 0.650 a 0.798.
- En el modelo final, el ingreso por persona tiene el coeficiente de mayor magnitud (-1.08). Son asociaciones, no causas.
