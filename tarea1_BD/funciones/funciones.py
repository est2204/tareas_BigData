# =========================================================
# Importaciones
# =========================================================
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# =========================================================
# Esquemas de los datos de entrada
# =========================================================
# Los CSV no traen encabezado. Cada esquema define el nombre y el tipo de
# las columnas, en el mismo orden que indica el enunciado.
# El nombre del ciclista y el de la ruta se llaman distinto para que no
# choquen al unir los datos.

# Ciclista: cédula (numérico), nombre completo (string), provincia (string)
ESQUEMA_CICLISTA = StructType([
    StructField("cedula", LongType(), False),
    StructField("nombre_completo", StringType(), True),
    StructField("provincia", StringType(), True),
])

# Ruta: código de ruta (numérico), nombre de ruta (string), kilómetros (decimal)
ESQUEMA_RUTA = StructType([
    StructField("codigo_ruta", IntegerType(), False),
    StructField("nombre_ruta", StringType(), True),
    StructField("kilometros", DoubleType(), True),
])

# Actividad: código de ruta (numérico), cédula (numérico), fecha (YYYY-MM-DD)
ESQUEMA_ACTIVIDAD = StructType([
    StructField("codigo_ruta", IntegerType(), False),
    StructField("cedula", LongType(), False),
    StructField("fecha", DateType(), True),
])

# Decimales al sumar o promediar kilómetros (evita ruido de punto flotante)
DECIMALES_KM = 2


# =========================================================
# Utilidades de Spark SQL
# =========================================================
def _nombre_vista(prefijo: str) -> str:
    """Genera un nombre único de vista temporal, para que no choquen entre llamadas."""
    return f"{prefijo}_{uuid.uuid4().hex[:12]}"


def _ejecutar_sql(consulta: str, **dataframes: DataFrame) -> DataFrame:
    """Registra cada dataframe como vista temporal y ejecuta la consulta.

    En la consulta, cada dataframe se escribe entre llaves con el nombre
    del argumento. Ejemplo:
        _ejecutar_sql("SELECT * FROM {ciclistas}", ciclistas=df_ciclistas)
    """
    spark = next(iter(dataframes.values())).sparkSession
    vistas = {}
    for nombre, df in dataframes.items():
        vistas[nombre] = _nombre_vista(nombre)
        df.createOrReplaceTempView(vistas[nombre])
    return spark.sql(consulta.format(**vistas))


# =========================================================
# Carga de datos
# =========================================================
def _cargar_csv(spark: SparkSession, ruta_archivo: str, esquema: StructType, prefijo: str) -> DataFrame:
    """Lee un CSV sin encabezado, separado por comas, con el esquema indicado.

    Crea una vista temporal con CREATE TEMPORARY VIEW ... USING csv.
    Las filas que no calzan con el esquema se descartan.
    """
    vista = _nombre_vista(prefijo)
    columnas = ", ".join(f"{c.name} {c.dataType.simpleString().upper()}" for c in esquema.fields)
    ruta = ruta_archivo.replace("\\", "\\\\").replace("'", "\\'")
    spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW {vista} ({columnas})
        USING csv
        OPTIONS (
            path '{ruta}',
            header 'false',
            sep ',',
            encoding 'UTF-8',
            dateFormat 'yyyy-MM-dd',
            mode 'DROPMALFORMED'
        )
    """)
    return spark.sql(f"SELECT * FROM {vista}")


def cargar_ciclistas(spark: SparkSession, ruta_archivo: str) -> DataFrame:
    """Carga el archivo de ciclistas: cedula, nombre_completo, provincia."""
    return _cargar_csv(spark, ruta_archivo, ESQUEMA_CICLISTA, "ciclista")


def cargar_rutas(spark: SparkSession, ruta_archivo: str) -> DataFrame:
    """Carga el archivo de rutas: codigo_ruta, nombre_ruta, kilometros."""
    return _cargar_csv(spark, ruta_archivo, ESQUEMA_RUTA, "ruta")


def cargar_actividades(spark: SparkSession, ruta_archivo: str) -> DataFrame:
    """Carga el archivo de actividades: codigo_ruta, cedula, fecha."""
    return _cargar_csv(spark, ruta_archivo, ESQUEMA_ACTIVIDAD, "actividad")


# =========================================================
# Unión de los datos
# =========================================================
def unir_datos(df_ciclistas: DataFrame, df_rutas: DataFrame, df_actividades: DataFrame) -> DataFrame:
    """Une los tres conjuntos de datos: ciclistas, rutas y actividades.

    Casos que menciona el enunciado:
    - Un ciclista que todavía no ha realizado actividades se conserva
      (LEFT JOIN), con codigo_ruta, nombre_ruta, kilometros y fecha en NULL.
    - Si un ciclista hace la misma ruta varias veces el mismo día, se
      conservan todas las filas: cada una es un recorrido y sus
      kilómetros cuentan.

    Además:
    - Una actividad cuya ruta no existe se descarta (INNER JOIN con rutas),
      porque no tiene kilómetros.
    - Una actividad de una cédula que no existe se descarta.

    Columnas: cedula, nombre_completo, provincia, codigo_ruta,
    nombre_ruta, kilometros, fecha.
    """
    return _ejecutar_sql("""
        WITH actividades_con_ruta AS (
            SELECT a.cedula,
                   a.codigo_ruta,
                   r.nombre_ruta,
                   r.kilometros,
                   a.fecha
            FROM {actividades} a
            INNER JOIN {rutas} r
                    ON a.codigo_ruta = r.codigo_ruta
        )
        SELECT c.cedula,
               c.nombre_completo,
               c.provincia,
               ar.codigo_ruta,
               ar.nombre_ruta,
               ar.kilometros,
               ar.fecha
        FROM {ciclistas} c
        LEFT JOIN actividades_con_ruta ar
               ON c.cedula = ar.cedula
    """, ciclistas=df_ciclistas, rutas=df_rutas, actividades=df_actividades)


# =========================================================
# Agregaciones parciales
# =========================================================
def calcular_km_por_persona(df_unido: DataFrame) -> DataFrame:
    """Total de kilómetros recorridos por persona.

    Recibe el resultado de unir_datos.
    Los ciclistas sin actividades aparecen con total_km = 0.
    Columnas: cedula, nombre_completo, provincia, total_km.
    """
    return _ejecutar_sql(f"""
        SELECT cedula,
               nombre_completo,
               provincia,
               ROUND(COALESCE(SUM(kilometros), 0.0), {DECIMALES_KM}) AS total_km
        FROM {{datos}}
        GROUP BY cedula, nombre_completo, provincia
    """, datos=df_unido)


def calcular_km_por_provincia(df_unido: DataFrame) -> DataFrame:
    """Total de kilómetros recorridos por provincia.

    Recibe el resultado de unir_datos.
    Una provincia cuyos ciclistas no tienen actividades aparece con 0.
    Columnas: provincia, total_km.
    """
    return _ejecutar_sql(f"""
        SELECT provincia,
               ROUND(COALESCE(SUM(kilometros), 0.0), {DECIMALES_KM}) AS total_km
        FROM {{datos}}
        GROUP BY provincia
    """, datos=df_unido)


def calcular_km_por_dia(df_unido: DataFrame) -> DataFrame:
    """Total de kilómetros recorridos por día, para cada ciclista.

    Recibe el resultado de unir_datos.
    Si un ciclista hizo varias actividades el mismo día (incluso la misma
    ruta repetida), se suman en una sola fila. Los ciclistas sin
    actividades no tienen días, así que no aparecen.
    Se guarda el ciclista en cada fila porque el promedio diario del
    ranking se calcula a partir de esta agregación.
    Columnas: cedula, nombre_completo, provincia, fecha, total_km.
    """
    return _ejecutar_sql(f"""
        SELECT cedula,
               nombre_completo,
               provincia,
               fecha,
               ROUND(SUM(kilometros), {DECIMALES_KM}) AS total_km
        FROM {{datos}}
        WHERE fecha IS NOT NULL
        GROUP BY cedula, nombre_completo, provincia, fecha
    """, datos=df_unido)


# =========================================================
# Resultados finales: top N de ciclistas por provincia
# =========================================================
def _validar_top_n(top_n) -> None:
    """Verifica que top_n sea un entero mayor o igual a 1."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n debe ser un entero mayor o igual a 1; se recibió {top_n!r}")


def _top_por_provincia(df: DataFrame, columna: str, top_n: int) -> DataFrame:
    """Devuelve los top_n ciclistas de cada provincia según la columna indicada.

    - Se excluyen los ciclistas con el valor en 0 o NULL (sin actividades).
    - Si una provincia tiene menos de top_n ciclistas, se devuelven los que haya.
    - En un empate se desempata por cédula, de menor a mayor, para que el
      resultado sea siempre el mismo y nunca pase de top_n por provincia.
    Columnas: provincia, posicion, cedula, nombre_completo, <columna>.
    """
    _validar_top_n(top_n)
    return _ejecutar_sql(f"""
        SELECT provincia, posicion, cedula, nombre_completo, {columna}
        FROM (
            SELECT provincia, cedula, nombre_completo, {columna},
                   ROW_NUMBER() OVER (
                       PARTITION BY provincia
                       ORDER BY {columna} DESC, cedula ASC
                   ) AS posicion
            FROM {{datos}}
            WHERE {columna} > 0
        ) ranking
        WHERE posicion <= {top_n}
    """, datos=df)


def obtener_top_por_km_total(df_km_por_persona: DataFrame, top_n: int = 5) -> DataFrame:
    """Top N de ciclistas por provincia según el total de kilómetros recorridos.

    Recibe el resultado de calcular_km_por_persona.
    Columnas: provincia, posicion, cedula, nombre_completo, total_km.
    """
    return _top_por_provincia(df_km_por_persona, "total_km", top_n)


def obtener_top_por_promedio_diario(df_km_por_dia: DataFrame, top_n: int = 5) -> DataFrame:
    """Top N de ciclistas por provincia según el promedio diario de kilómetros.

    Recibe el resultado de calcular_km_por_dia.
    El promedio diario es el promedio de los kilómetros de cada día con
    actividad: los días sin actividad no se cuentan.
    Columnas: provincia, posicion, cedula, nombre_completo, promedio_diario_km.
    """
    _validar_top_n(top_n)
    df_promedios = _ejecutar_sql(f"""
        SELECT cedula,
               nombre_completo,
               provincia,
               ROUND(AVG(total_km), {DECIMALES_KM}) AS promedio_diario_km
        FROM {{km_por_dia}}
        GROUP BY cedula, nombre_completo, provincia
    """, km_por_dia=df_km_por_dia)
    return _top_por_provincia(df_promedios, "promedio_diario_km", top_n)
