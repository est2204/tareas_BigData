# Tarea 1 - Big Data

Top 5 de ciclistas por provincia según el total de kilómetros recorridos y
según el promedio diario de kilómetros, usando PySpark (Spark SQL) y pytest.

El manual completo está en `doc/manual.pdf`.

## Ejecutar con Docker

```bash
docker build -t tarea1-bd .
docker run --rm tarea1-bd              # programa principal
docker run --rm tarea1-bd pytest       # pruebas unitarias
```

## Ejecutar en el contenedor del curso

```bash
docker run -p 8888:8888 -i -t -v $(pwd)/.:/t1 bigdatafull /bin/bash
source /opt/venv/bin/activate
cd /t1
spark-submit programaciclista.py ciclista.csv ruta.csv actividad.csv
pytest
```

## Estructura

| Archivo | Contenido |
|---|---|
| `programaciclista.py` | Programa principal |
| `funciones/funciones.py` | Carga, unión, agregaciones parciales y top N |
| `tests.py` | 44 pruebas unitarias |
| `conftest.py` | Sesión de Spark compartida por las pruebas |
| `ciclista.csv`, `ruta.csv`, `actividad.csv` | Datos de prueba en CSV, sin encabezado |
