"""Programa principal de la Tarea 1.

Dada la información de ciclistas, rutas y actividades, muestra el top 5 de
ciclistas por provincia según el total de kilómetros recorridos y según el
promedio diario de kilómetros recorridos.

Uso:
    spark-submit programaciclista.py ciclista.csv ruta.csv actividad.csv
"""
# =========================================================
# Importaciones
# =========================================================
import os
import sys

from pyspark.sql import SparkSession

from funciones import (
    cargar_ciclistas,
    cargar_rutas,
    cargar_actividades,
    unir_datos,
    calcular_km_por_persona,
    calcular_km_por_provincia,
    calcular_km_por_dia,
    obtener_top_por_km_total,
    obtener_top_por_promedio_diario,
)

# =========================================================
# Constantes
# =========================================================
USO = "Uso: spark-submit programaciclista.py ciclista.csv ruta.csv actividad.csv"
CANTIDAD_ARCHIVOS = 3
TOP_N = 5
FILAS_MUESTRA = 10   # filas a mostrar de las tablas grandes


# =========================================================
# Funciones auxiliares
# =========================================================
def validar_argumentos(argumentos):
    """Valida la cantidad de archivos, su extensión y que existan."""
    if len(argumentos) != CANTIDAD_ARCHIVOS:
        sys.exit(f"Error: se esperaban {CANTIDAD_ARCHIVOS} archivos.\n{USO}")
    for archivo in argumentos:
        if not archivo.lower().endswith(".csv"):
            sys.exit(f"Error: '{archivo}' no es un archivo .csv.\n{USO}")
        if not os.path.isfile(archivo):
            sys.exit(f"Error: no existe el archivo '{archivo}'.")


# =========================================================
# Función principal
# =========================================================
def main():
    argumentos = sys.argv[1:]
    validar_argumentos(argumentos)
    archivo_ciclistas, archivo_rutas, archivo_actividades = argumentos

    spark = (
        SparkSession.builder
        .appName("Tarea1")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # Carga de datos
    df_ciclistas = cargar_ciclistas(spark, archivo_ciclistas)
    df_rutas = cargar_rutas(spark, archivo_rutas)
    df_actividades = cargar_actividades(spark, archivo_actividades)

    # Unión de los datos
    df_unido = unir_datos(df_ciclistas, df_rutas, df_actividades).cache()

    # Agregaciones parciales
    df_km_persona = calcular_km_por_persona(df_unido)
    df_km_provincia = calcular_km_por_provincia(df_unido)
    df_km_dia = calcular_km_por_dia(df_unido)

    # Resultados finales
    df_top_total = obtener_top_por_km_total(df_km_persona, TOP_N)
    df_top_promedio = obtener_top_por_promedio_diario(df_km_dia, TOP_N)

    # Mostrar resultados
    print(f"\n=== Unión de los datos: {df_unido.count()} filas (muestra) ===")
    df_unido.orderBy("cedula", "fecha").show(FILAS_MUESTRA, truncate=False)

    print(f"=== Agregación parcial: total de km por persona ({df_km_persona.count()} ciclistas) ===")
    df_km_persona.orderBy("total_km", ascending=False).show(FILAS_MUESTRA, truncate=False)

    print("=== Agregación parcial: total de km por provincia ===")
    df_km_provincia.orderBy("total_km", ascending=False).show(truncate=False)

    print(f"=== Agregación parcial: total de km por día ({df_km_dia.count()} filas) ===")
    df_km_dia.orderBy("fecha", "cedula").show(FILAS_MUESTRA, truncate=False)

    print(f"=== Top {TOP_N} por provincia: total de km recorridos ===")
    df_top_total.orderBy("provincia", "posicion").show(50, truncate=False)

    print(f"=== Top {TOP_N} por provincia: promedio diario de km recorridos ===")
    df_top_promedio.orderBy("provincia", "posicion").show(50, truncate=False)

    spark.stop()


# =========================================================
# Punto de entrada
# =========================================================
if __name__ == "__main__":
    main()
