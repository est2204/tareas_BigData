# =========================================================
# Imagen para la Tarea 1 - Big Data
# Contiene Python 3.11, Java 17, PySpark 3.5 y pytest.
#
# Construir:
#   docker build -t tarea1-bd .
# Ejecutar el programa principal (es el comando por defecto):
#   docker run --rm tarea1-bd
# Ejecutar las pruebas:
#   docker run --rm tarea1-bd pytest
# =========================================================
FROM python:3.11-slim-bookworm

# Java es obligatorio para Spark. procps aporta "ps", que usan los
# scripts de Spark al arrancar.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

# Ruta de Java sin depender de la arquitectura (amd64 o arm64, por ejemplo Mac M1-M4)
RUN ln -s "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /opt/java
ENV JAVA_HOME=/opt/java \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYSPARK_PYTHON=python3

WORKDIR /t1

# Primero las dependencias, para que Docker las reutilice si solo cambia el código
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código y datos de la tarea
COPY . .

# Por defecto ejecuta el programa principal con los datos de ejemplo
CMD ["spark-submit", "programaciclista.py", "ciclista.csv", "ruta.csv", "actividad.csv"]
