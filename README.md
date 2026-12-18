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
(Completar después de ejecutar.)
