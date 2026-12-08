"""
Access to the project PostGIS database (``refocus_db``, JRC BDAP).

No credential is stored in the code. Connection parameters are taken from the
standard libpq environment variables, e.g.:

    export PGHOST=<host> PGPORT=<port> PGDATABASE=refocus_db PGUSER=<user>
    export PGPASSWORD=<password>        # or use a ~/.pgpass file

They are used by SQLAlchemy/psycopg2 and by the GDAL ``PG:`` driver (ogr2ogr).
See README.md ("Database") for the tables that are read or written.
"""

import os
from functools import lru_cache
from io import StringIO

import pandas as pd
import psycopg2
from sqlalchemy import create_engine


def _env(name, default=None):
    value = os.environ.get(name, default)
    if not value:
        raise RuntimeError(
            f"Environment variable {name} is not set (see scripts/README.md, 'Database')."
        )
    return value


@lru_cache(maxsize=None)
def engine():
    """SQLAlchemy engine. The password is resolved by libpq (PGPASSWORD / ~/.pgpass)."""
    url = (
        f"postgresql+psycopg2://{_env('PGUSER')}@{_env('PGHOST')}:"
        f"{_env('PGPORT', '5432')}/{_env('PGDATABASE')}"
    )
    return create_engine(url)


def get_sql(sql):
    """Run a SELECT statement and return a DataFrame."""
    return pd.read_sql(sql, engine())


def _run(callback):
    """Open a psycopg2 connection (libpq env variables), run `callback(cursor)`, commit, close."""
    conn = psycopg2.connect()
    try:
        with conn, conn.cursor() as cur:
            callback(cur)
    finally:
        conn.close()


def execute(sql):
    """Run a statement that returns nothing (DDL, ALTER, ...)."""
    _run(lambda cur: cur.execute(sql))


def ogr_connection():
    """Connection string for GDAL/OGR (password resolved by libpq)."""
    return (
        f'PG:"host={_env("PGHOST")} port={_env("PGPORT", "5432")} '
        f'dbname={_env("PGDATABASE")} user={_env("PGUSER")}"'
    )


def push_dataframe(df, table_name, index_columns=()):
    """
    (Re)create ``schema.table`` from a DataFrame (index included) using COPY.

    Cleaned version of the original ``PushDF3`` helper: the table structure is
    created from the DataFrame dtypes, rows are copied in bulk, then indexes are
    built. The resulting table is identical to the one written by ``PushDF3``.
    """
    schema, table = table_name.lower().split(".")
    execute(f"DROP TABLE IF EXISTS {schema}.{table}")
    df.head(0).to_sql(table, engine(), schema=schema, index=True)

    buffer = StringIO()
    df.to_csv(buffer, header=False)
    buffer.seek(0)
    _run(lambda cur: cur.copy_expert(f"COPY {schema}.{table} FROM STDIN WITH (FORMAT csv)", buffer))

    for column in index_columns:
        execute(f"CREATE INDEX ON {schema}.{table} ({column})")
