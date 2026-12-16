"""
Database Connection Module.

This module provides functions to establish connections to MySQL databases
using different connectors for various use cases.

Functions:
    mysql_connector: Creates a MySQL connection using mysql.connector.
    pandas_mysql_connector: Creates a SQLAlchemy engine for pandas operations.

Examples:
    >>> db_host, db_user, db_pass, db_name = fetch_secrets.secret_import()
    >>> db_con = mysql_connector(db_host, db_user, db_pass, db_name)
    >>> engine = pandas_mysql_connector(db_host, db_user, db_pass, db_name)
"""
import threading
from sqlalchemy import create_engine
import mysql.connector as mysql

import fetch_secrets

_ENGINE_CACHE = {}
_ENGINE_CACHE_LOCK = threading.Lock()


def dispose_cached_engines():
    """Dispose and clear all cached SQLAlchemy engines."""
    with _ENGINE_CACHE_LOCK:
        engines = list(_ENGINE_CACHE.values())
        _ENGINE_CACHE.clear()
    for engine in engines:
        try:
            engine.dispose()
        except Exception:  # pylint: disable=broad-exception-caught
            pass


def mysql_connector(mysql_host, mysql_user, mysql_password, mysql_database_name):
    """
    Estabilishes a connection to the database.

    Args:
    host (str): The host of the database

    user (str): The user of the database

    password (str): The password of the database

    database (str): The name of the database

    Returns:
    mysql.connector.connection.MySQLConnection: The connection to the database
    """
    try:
        mysql_con = mysql.connect(
            host = mysql_host,
            user = mysql_user,
            password = mysql_password,
            database = mysql_database_name
        )
        return mysql_con

    except mysql.Error as e:
        raise mysql.Error("Could not connect to the database.") from e

def pandas_mysql_connector(mysql_host, mysql_user, mysql_password, mysql_database_name):
    """
    Estabilishes a connection to the database.

    Reuses a thread-safe cached SQLAlchemy engine per connection signature so
    repeated helper calls share a bounded connection pool instead of exhausting
    MySQL max_connections under parallel workloads.

    Args:
    host (str): The host of the database

    user (str): The user of the database

    password (str): The password of the database

    database (str): The name of the database

    Returns:
    sqlalchemy.engine.base.Engine: The connection to the database
    """
    try:
        host = mysql_host
        user = mysql_user
        password = mysql_password
        database = mysql_database_name
        cache_key = (host, user, password, database)
        with _ENGINE_CACHE_LOCK:
            cached_engine = _ENGINE_CACHE.get(cache_key)
            if cached_engine is not None:
                return cached_engine
            mysql_con = create_engine(
                f"mysql+mysqlconnector://{user}:{password}@{host}/{database}",
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                pool_recycle=3600,
                pool_timeout=30,
            )
            _ENGINE_CACHE[cache_key] = mysql_con
            return mysql_con

    except mysql.Error as e:
        raise mysql.Error("Could not connect to the database.") from e

# Test the database connection functions
if __name__ == "__main__":
    db_host, db_user, db_pass, db_name = fetch_secrets.secret_import()
    print(type(db_host), type(db_user), type(db_pass), type(db_name))
    db_con = pandas_mysql_connector(db_host, db_user, db_pass, db_name)
    print(db_con)
