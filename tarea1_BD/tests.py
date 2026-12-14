"""Pruebas unitarias de la Tarea 1.

Se ejecutan con:  pytest

Cada prueba arma datos pequeños en memoria y llama a una sola función.
Las pruebas de agregaciones y de resultados finales parten de dataframes
intermedios ya construidos, sin pasar por la unión de los datos.
"""
from datetime import date

import pytest
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from funciones import (
    ESQUEMA_CICLISTA,
    ESQUEMA_RUTA,
    ESQUEMA_ACTIVIDAD,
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
# Esquemas de los dataframes intermedios
# =========================================================
ESQUEMA_UNIDO = StructType([
    StructField("cedula", LongType(), False),
    StructField("nombre_completo", StringType(), True),
    StructField("provincia", StringType(), True),
    StructField("codigo_ruta", IntegerType(), True),
    StructField("nombre_ruta", StringType(), True),
    StructField("kilometros", DoubleType(), True),
    StructField("fecha", DateType(), True),
])

ESQUEMA_KM_PERSONA = StructType([
    StructField("cedula", LongType(), False),
    StructField("nombre_completo", StringType(), True),
    StructField("provincia", StringType(), True),
    StructField("total_km", DoubleType(), True),
])

ESQUEMA_KM_DIA = StructType([
    StructField("cedula", LongType(), False),
    StructField("nombre_completo", StringType(), True),
    StructField("provincia", StringType(), True),
    StructField("fecha", DateType(), True),
    StructField("total_km", DoubleType(), True),
])

DIA_1 = date(2026, 10, 1)
DIA_2 = date(2026, 10, 2)
DIA_3 = date(2026, 10, 3)


# =========================================================
# Utilidades
# =========================================================
def filas(df, *columnas):
    """Devuelve las filas del dataframe como lista ordenada de tuplas."""
    seleccion = df.select(*columnas) if columnas else df
    return sorted(tuple(fila) for fila in seleccion.collect())


def unir(spark, ciclistas, rutas, actividades):
    """Crea los tres dataframes de entrada en memoria y los une."""
    return unir_datos(
        spark.createDataFrame(ciclistas, ESQUEMA_CICLISTA),
        spark.createDataFrame(rutas, ESQUEMA_RUTA),
        spark.createDataFrame(actividades, ESQUEMA_ACTIVIDAD),
    )


def km_por_persona(spark, datos):
    return spark.createDataFrame(datos, ESQUEMA_KM_PERSONA)


def km_por_dia(spark, datos):
    return spark.createDataFrame(datos, ESQUEMA_KM_DIA)


# =========================================================
# 1. Carga de datos
# =========================================================
def test_carga_csv_sin_encabezado_con_tipos_correctos(spark_session, tmp_path):
    (tmp_path / "ciclista.csv").write_text("111,Ana Mora,San José\n222,Luis Vargas,Limón\n", encoding="utf-8")
    (tmp_path / "ruta.csv").write_text("10,Vuelta al Irazú,84.51\n", encoding="utf-8")
    (tmp_path / "actividad.csv").write_text("10,111,2026-10-01\n", encoding="utf-8")

    ciclistas = cargar_ciclistas(spark_session, str(tmp_path / "ciclista.csv"))
    rutas = cargar_rutas(spark_session, str(tmp_path / "ruta.csv"))
    actividades = cargar_actividades(spark_session, str(tmp_path / "actividad.csv"))

    assert ciclistas.columns == ["cedula", "nombre_completo", "provincia"]
    assert filas(ciclistas) == [(111, "Ana Mora", "San José"), (222, "Luis Vargas", "Limón")]
    assert filas(rutas) == [(10, "Vuelta al Irazú", 84.51)]
    assert filas(actividades) == [(10, 111, DIA_1)]


# =========================================================
# 2. Unión de los datos
# =========================================================
def test_union_caso_normal_agrega_datos_de_ruta(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José")],
              [(10, "Irazú", 50.0)],
              [(10, 1, DIA_1)])
    assert filas(df) == [(1, "Ana", "San José", 10, "Irazú", 50.0, DIA_1)]


def test_union_tiene_las_columnas_esperadas(spark_session):
    df = unir(spark_session, [(1, "Ana", "San José")], [(10, "Irazú", 50.0)], [(10, 1, DIA_1)])
    assert df.columns == ["cedula", "nombre_completo", "provincia",
                          "codigo_ruta", "nombre_ruta", "kilometros", "fecha"]


def test_union_conserva_ciclista_sin_actividades(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José"), (2, "Luis", "Cartago")],
              [(10, "Irazú", 50.0)],
              [(10, 1, DIA_1)])
    assert (2, "Luis", "Cartago", None, None, None, None) in filas(df)
    assert df.count() == 2


def test_union_conserva_misma_ruta_varias_veces_el_mismo_dia(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José")],
              [(10, "Irazú", 50.0)],
              [(10, 1, DIA_1), (10, 1, DIA_1), (10, 1, DIA_1)])
    assert df.count() == 3


def test_union_descarta_actividad_con_ruta_inexistente(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José")],
              [(10, "Irazú", 50.0)],
              [(10, 1, DIA_1), (99, 1, DIA_1)])
    assert filas(df, "codigo_ruta") == [(10,)]


def test_union_descarta_actividad_con_cedula_inexistente(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José")],
              [(10, "Irazú", 50.0)],
              [(10, 1, DIA_1), (10, 999, DIA_1)])
    assert filas(df, "cedula") == [(1,)]


def test_union_varios_ciclistas_y_rutas(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José"), (2, "Luis", "Cartago")],
              [(10, "Irazú", 50.0), (20, "Orosi", 30.0)],
              [(10, 1, DIA_1), (20, 1, DIA_2), (20, 2, DIA_1)])
    assert filas(df, "cedula", "codigo_ruta", "kilometros") == [
        (1, 10, 50.0), (1, 20, 30.0), (2, 20, 30.0)]


def test_union_sin_actividades_conserva_a_todos_los_ciclistas(spark_session):
    df = unir(spark_session,
              [(1, "Ana", "San José"), (2, "Luis", "Cartago")],
              [(10, "Irazú", 50.0)],
              [])
    assert filas(df, "cedula", "kilometros") == [(1, None), (2, None)]


def test_union_sin_ciclistas_da_resultado_vacio(spark_session):
    df = unir(spark_session, [], [(10, "Irazú", 50.0)], [(10, 1, DIA_1)])
    assert df.count() == 0


# =========================================================
# 3. Agregaciones parciales (parten de datos ya unidos)
# =========================================================
@pytest.fixture
def datos_unidos(spark_session):
    """Dataframe ya unido, construido directamente en memoria."""
    return spark_session.createDataFrame([
        (1, "Ana", "San José", 10, "Irazú", 50.0, DIA_1),
        (1, "Ana", "San José", 10, "Irazú", 50.0, DIA_1),   # misma ruta, mismo día
        (1, "Ana", "San José", 20, "Orosi", 30.5, DIA_2),
        (2, "Luis", "San José", 20, "Orosi", 30.5, DIA_1),
        (3, "Eva", "Cartago", 30, "Prusia", 12.25, DIA_3),
        (4, "Juan", "Limón", None, None, None, None),        # sin actividades
    ], ESQUEMA_UNIDO)


def test_km_por_persona_suma_todas_las_actividades(datos_unidos):
    resultado = filas(calcular_km_por_persona(datos_unidos), "cedula", "total_km")
    assert resultado == [(1, 130.5), (2, 30.5), (3, 12.25), (4, 0.0)]


def test_km_por_persona_sin_actividades_es_cero(datos_unidos):
    df = calcular_km_por_persona(datos_unidos)
    assert filas(df.where("cedula = 4")) == [(4, "Juan", "Limón", 0.0)]


def test_km_por_persona_una_fila_por_ciclista(datos_unidos):
    assert calcular_km_por_persona(datos_unidos).count() == 4


def test_km_por_persona_columnas(datos_unidos):
    assert calcular_km_por_persona(datos_unidos).columns == [
        "cedula", "nombre_completo", "provincia", "total_km"]


def test_km_por_persona_redondea_a_dos_decimales(spark_session):
    df = spark_session.createDataFrame([
        (1, "Ana", "San José", 10, "A", 0.1, DIA_1),
        (1, "Ana", "San José", 20, "B", 0.2, DIA_1),
    ], ESQUEMA_UNIDO)
    assert filas(calcular_km_por_persona(df), "total_km") == [(0.3,)]


def test_km_por_provincia_suma_ciclistas_de_la_misma_provincia(datos_unidos):
    resultado = filas(calcular_km_por_provincia(datos_unidos))
    assert resultado == [("Cartago", 12.25), ("Limón", 0.0), ("San José", 161.0)]


def test_km_por_provincia_columnas(datos_unidos):
    assert calcular_km_por_provincia(datos_unidos).columns == ["provincia", "total_km"]


def test_km_por_dia_junta_actividades_del_mismo_dia(datos_unidos):
    resultado = filas(calcular_km_por_dia(datos_unidos), "cedula", "fecha", "total_km")
    assert resultado == [
        (1, DIA_1, 100.0),   # dos veces la misma ruta el mismo día
        (1, DIA_2, 30.5),
        (2, DIA_1, 30.5),
        (3, DIA_3, 12.25),
    ]


def test_km_por_dia_excluye_ciclistas_sin_actividades(datos_unidos):
    df = calcular_km_por_dia(datos_unidos)
    assert df.where("cedula = 4").count() == 0


def test_km_por_dia_columnas(datos_unidos):
    assert calcular_km_por_dia(datos_unidos).columns == [
        "cedula", "nombre_completo", "provincia", "fecha", "total_km"]


def test_agregaciones_con_dataframe_vacio(spark_session):
    vacio = spark_session.createDataFrame([], ESQUEMA_UNIDO)
    assert calcular_km_por_persona(vacio).count() == 0
    assert calcular_km_por_provincia(vacio).count() == 0
    assert calcular_km_por_dia(vacio).count() == 0


# =========================================================
# 4. Resultados finales (parten de agregaciones ya construidas)
# =========================================================
def test_top_km_total_ordena_de_mayor_a_menor(spark_session):
    df = km_por_persona(spark_session, [
        (1, "Ana", "San José", 30.0),
        (2, "Luis", "San José", 90.0),
        (3, "Eva", "San José", 60.0),
    ])
    resultado = filas(obtener_top_por_km_total(df), "posicion", "cedula", "total_km")
    assert resultado == [(1, 2, 90.0), (2, 3, 60.0), (3, 1, 30.0)]


def test_top_km_total_corta_en_cinco_por_provincia(spark_session):
    df = km_por_persona(spark_session, [(i, f"C{i}", "San José", float(i)) for i in range(1, 9)])
    resultado = obtener_top_por_km_total(df)
    assert filas(resultado, "cedula") == [(4,), (5,), (6,), (7,), (8,)]


def test_top_km_total_es_independiente_por_provincia(spark_session):
    df = km_por_persona(spark_session,
                        [(i, f"SJ{i}", "San José", 100.0 + i) for i in range(1, 7)]
                        + [(10 + i, f"L{i}", "Limón", float(i)) for i in range(1, 3)])
    resultado = obtener_top_por_km_total(df)
    conteo = dict(filas(resultado.groupBy("provincia").count()))
    assert conteo == {"San José": 5, "Limón": 2}


def test_top_km_total_provincia_con_menos_de_n_ciclistas(spark_session):
    df = km_por_persona(spark_session, [
        (1, "Ana", "Cartago", 10.0),
        (2, "Luis", "Cartago", 20.0),
    ])
    assert obtener_top_por_km_total(df).count() == 2


def test_top_km_total_excluye_ciclistas_sin_km(spark_session):
    df = km_por_persona(spark_session, [
        (1, "Ana", "Cartago", 10.0),
        (2, "Luis", "Cartago", 0.0),
    ])
    assert filas(obtener_top_por_km_total(df), "cedula") == [(1,)]


def test_top_km_total_empate_se_desempata_por_cedula(spark_session):
    df = km_por_persona(spark_session, [
        (30, "C", "Heredia", 50.0),
        (10, "A", "Heredia", 50.0),
        (20, "B", "Heredia", 50.0),
    ])
    resultado = filas(obtener_top_por_km_total(df, top_n=2), "posicion", "cedula")
    assert resultado == [(1, 10), (2, 20)]


def test_top_km_total_con_otro_top_n(spark_session):
    df = km_por_persona(spark_session, [(i, f"C{i}", "Alajuela", float(i)) for i in range(1, 6)])
    assert filas(obtener_top_por_km_total(df, top_n=1), "cedula") == [(5,)]


def test_top_km_total_columnas(spark_session):
    df = km_por_persona(spark_session, [(1, "Ana", "San José", 10.0)])
    assert obtener_top_por_km_total(df).columns == [
        "provincia", "posicion", "cedula", "nombre_completo", "total_km"]


def test_top_km_total_con_dataframe_vacio(spark_session):
    assert obtener_top_por_km_total(km_por_persona(spark_session, [])).count() == 0


@pytest.mark.parametrize("top_n_invalido", [0, -1, 2.5, "5", None, True])
def test_top_km_total_top_n_invalido_lanza_error(spark_session, top_n_invalido):
    df = km_por_persona(spark_session, [(1, "Ana", "San José", 10.0)])
    with pytest.raises(ValueError):
        obtener_top_por_km_total(df, top_n=top_n_invalido)


def test_top_promedio_diario_calcula_el_promedio(spark_session):
    df = km_por_dia(spark_session, [
        (1, "Ana", "San José", DIA_1, 100.0),
        (1, "Ana", "San José", DIA_2, 50.0),
        (2, "Luis", "San José", DIA_1, 80.0),
    ])
    resultado = filas(obtener_top_por_promedio_diario(df), "posicion", "cedula", "promedio_diario_km")
    assert resultado == [(1, 2, 80.0), (2, 1, 75.0)]


def test_top_promedio_diario_puede_diferir_del_total(spark_session):
    # Ana recorre más en total, pero Luis tiene mejor promedio diario
    df = km_por_dia(spark_session, [
        (1, "Ana", "Cartago", DIA_1, 40.0),
        (1, "Ana", "Cartago", DIA_2, 40.0),
        (1, "Ana", "Cartago", DIA_3, 40.0),
        (2, "Luis", "Cartago", DIA_1, 70.0),
    ])
    resultado = filas(obtener_top_por_promedio_diario(df, top_n=1), "cedula")
    assert resultado == [(2,)]


def test_top_promedio_diario_redondea_a_dos_decimales(spark_session):
    df = km_por_dia(spark_session, [
        (1, "Ana", "Limón", DIA_1, 10.0),
        (1, "Ana", "Limón", DIA_2, 10.0),
        (1, "Ana", "Limón", DIA_3, 11.0),
    ])
    assert filas(obtener_top_por_promedio_diario(df), "promedio_diario_km") == [(10.33,)]


def test_top_promedio_diario_corta_en_cinco_por_provincia(spark_session):
    df = km_por_dia(spark_session, [(i, f"C{i}", "Guanacaste", DIA_1, float(i)) for i in range(1, 8)])
    assert obtener_top_por_promedio_diario(df).count() == 5


def test_top_promedio_diario_columnas(spark_session):
    df = km_por_dia(spark_session, [(1, "Ana", "San José", DIA_1, 10.0)])
    assert obtener_top_por_promedio_diario(df).columns == [
        "provincia", "posicion", "cedula", "nombre_completo", "promedio_diario_km"]


def test_top_promedio_diario_con_dataframe_vacio(spark_session):
    assert obtener_top_por_promedio_diario(km_por_dia(spark_session, [])).count() == 0


def test_top_promedio_diario_top_n_invalido_lanza_error(spark_session):
    df = km_por_dia(spark_session, [(1, "Ana", "San José", DIA_1, 10.0)])
    with pytest.raises(ValueError):
        obtener_top_por_promedio_diario(df, top_n=0)


# =========================================================
# 5. Prueba de punta a punta
# =========================================================
def test_flujo_completo_desde_la_union_hasta_el_top(spark_session):
    unido = unir(spark_session,
                 [(1, "Ana", "San José"), (2, "Luis", "San José"), (3, "Eva", "Cartago")],
                 [(10, "Irazú", 50.0), (20, "Orosi", 20.0)],
                 [(10, 1, DIA_1), (20, 1, DIA_1), (10, 2, DIA_1), (10, 2, DIA_2)])

    top_total = filas(obtener_top_por_km_total(calcular_km_por_persona(unido)),
                      "provincia", "posicion", "cedula", "total_km")
    assert top_total == [("San José", 1, 2, 100.0), ("San José", 2, 1, 70.0)]

    top_promedio = filas(obtener_top_por_promedio_diario(calcular_km_por_dia(unido)),
                         "provincia", "posicion", "cedula", "promedio_diario_km")
    assert top_promedio == [("San José", 1, 1, 70.0), ("San José", 2, 2, 50.0)]
