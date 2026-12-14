"""Configuración compartida de pytest.

Crea una sola sesión de Spark para todas las pruebas, como indica el FAQ.
"""
import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark_session():
    """Sesión de Spark local que comparten todas las pruebas."""
    spark = (
        SparkSession.builder
        .appName("pruebas_tarea1")
        .master("local[1]")
        .config("spark.sql.shuffle.partitions", "1")   # más rápido con datos pequeños
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    yield spark
    spark.stop()
