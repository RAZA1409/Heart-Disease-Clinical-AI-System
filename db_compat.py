"""
PostgreSQL Compatibility Adapter (Psycopg 3)

Provides SQLite-compatible connection, cursor, placeholder translation, and hybrid row
interfaces for PostgreSQL when DATABASE_URL is configured, allowing existing direct SQL
and SQLite-style code paths to operate without an ORM rewrite.
"""

import os
import re
import sqlite3
from urllib.parse import urlsplit, urlunsplit

import psycopg

SUPPORTED_PG_SCHEMES = ("postgres", "postgresql", "postgresql+psycopg")
_DOLLAR_TAG_RE = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")


def get_configured_database_url():
    """Return stripped DATABASE_URL when configured, or None to select default SQLite."""
    raw = os.getenv("DATABASE_URL")
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def is_postgres_configured():
    """Return True if DATABASE_URL is configured (PostgreSQL mode enabled)."""
    return get_configured_database_url() is not None


def is_postgres_url(url):
    """Return True if *url* uses a recognized PostgreSQL URI scheme."""
    if not url or not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped or "://" not in stripped:
        return False
    scheme = urlsplit(stripped).scheme.lower()
    return scheme in SUPPORTED_PG_SCHEMES


def normalize_postgres_url(url):
    """
    Normalize a PostgreSQL URL (including Render's legacy ``postgres://`` prefix
    or ``postgresql+psycopg://``) to standard ``postgresql://...`` for Psycopg 3.
    Raises ValueError for empty or non-PostgreSQL URLs; never falls back to SQLite.
    """
    if not url or not isinstance(url, str) or not url.strip():
        raise ValueError("DATABASE_URL must be a non-empty PostgreSQL connection string.")
    stripped = url.strip()
    parsed = urlsplit(stripped)
    scheme = parsed.scheme.lower()
    if scheme not in SUPPORTED_PG_SCHEMES:
        raise ValueError(
            f"Unsupported DATABASE_URL scheme '{parsed.scheme or 'none'}'. "
            "Expected 'postgresql://' or 'postgres://'."
        )
    if not parsed.netloc:
        raise ValueError("Invalid DATABASE_URL: missing host/authority component.")
    return urlunsplit(("postgresql", parsed.netloc, parsed.path, parsed.query, parsed.fragment))


def to_sqlalchemy_postgres_url(url):
    """Normalize *url* to ``postgresql+psycopg://...`` for SQLAlchemy & Alembic."""
    pg_url = normalize_postgres_url(url)
    return "postgresql+psycopg://" + pg_url[len("postgresql://"):]


def mask_database_url(url):
    """Return *url* with any embedded password masked for safe logging/error output."""
    if not url:
        return ""
    try:
        parsed = urlsplit(url.strip())
        if "@" not in parsed.netloc:
            return url.strip()
        userinfo, hostinfo = parsed.netloc.rsplit("@", 1)
        if ":" in userinfo:
            user, _ = userinfo.split(":", 1)
            safe_netloc = f"{user}:***@{hostinfo}"
        else:
            safe_netloc = f"{userinfo}@{hostinfo}"
        return urlunsplit((parsed.scheme, safe_netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        return "<masked-database-url>"


def get_integrity_error_types():
    """Return tuple of DB-API IntegrityError exception classes across active drivers."""
    return (sqlite3.IntegrityError, psycopg.IntegrityError)


def _scan_sql_with_qmarks(sql, convert_qmarks=True, escape_percents=False):
    """
    Lexically scan SQL and optionally translate unquoted/uncommented ``?``
    placeholders to ``%s`` (and optionally escape bare ``%`` to ``%%``).

    Preserves ``?`` inside:
      - single-quoted strings ('...' and PostgreSQL E'...' backslash escapes)
      - double-quoted identifiers ("...")
      - line comments (-- ...\\n)
      - nested block comments (/* ... /* ... */ ... */)
      - PostgreSQL dollar-quoted literals ($$...$$ and $tag$...$tag$)

    Returns ``(converted_sql, qmark_count)``.
    """
    if not isinstance(sql, str):
        raise TypeError(f"SQL statement must be str, got {type(sql).__name__}")

    out = []
    qmark_count = 0
    n = len(sql)
    i = 0

    def emit_char(ch):
        if escape_percents and ch == "%":
            out.append("%%")
        else:
            out.append(ch)

    while i < n:
        ch = sql[i]

        # 1. PostgreSQL E'...' / e'...' escape string literal
        if ch in ("E", "e") and i + 1 < n and sql[i + 1] == "'" and (
            i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_")
        ):
            emit_char(ch)
            out.append("'")
            i += 2
            while i < n:
                c = sql[i]
                if c == "\\" and i + 1 < n:
                    out.append(c)
                    emit_char(sql[i + 1])
                    i += 2
                elif c == "'":
                    out.append("'")
                    i += 1
                    if i < n and sql[i] == "'":
                        out.append("'")
                        i += 1
                    else:
                        break
                else:
                    emit_char(c)
                    i += 1
            continue

        # 2. Standard single-quoted string literal ('...''...')
        if ch == "'":
            out.append("'")
            i += 1
            while i < n:
                c = sql[i]
                if c == "'":
                    out.append("'")
                    i += 1
                    if i < n and sql[i] == "'":
                        out.append("'")
                        i += 1
                    else:
                        break
                else:
                    emit_char(c)
                    i += 1
            continue

        # 3. Double-quoted identifier ("...""...")
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = sql[i]
                if c == '"':
                    out.append('"')
                    i += 1
                    if i < n and sql[i] == '"':
                        out.append('"')
                        i += 1
                    else:
                        break
                else:
                    emit_char(c)
                    i += 1
            continue

        # 4. SQL line comment (-- ...)
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            out.append("--")
            i += 2
            while i < n:
                c = sql[i]
                emit_char(c)
                i += 1
                if c == "\n":
                    break
            continue

        # 5. Block comment (/* ... */ with PostgreSQL nesting support)
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            out.append("/*")
            i += 2
            depth = 1
            while i < n and depth > 0:
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    out.append("/*")
                    depth += 1
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    out.append("*/")
                    depth -= 1
                    i += 2
                else:
                    emit_char(sql[i])
                    i += 1
            continue

        # 6. PostgreSQL dollar-quoted string ($$...$$ or $tag$...$tag$)
        if ch == "$":
            m = _DOLLAR_TAG_RE.match(sql, i)
            if m:
                tag = m.group(0)
                end_idx = sql.find(tag, m.end())
                if end_idx != -1:
                    chunk = sql[i : end_idx + len(tag)]
                    out.append(chunk.replace("%", "%%") if escape_percents else chunk)
                    i = end_idx + len(tag)
                    continue

        # 7. Bind placeholder `?`
        if ch == "?":
            qmark_count += 1
            if convert_qmarks:
                out.append("%s")
            else:
                out.append("?")
            i += 1
            continue

        # 8. Normal SQL token
        emit_char(ch)
        i += 1

    return "".join(out), qmark_count


def convert_qmark_to_pyformat(sql):
    """Convert SQLite ``?`` placeholders outside quotes and comments to Psycopg ``%s``."""
    converted, _ = _scan_sql_with_qmarks(sql, convert_qmarks=True, escape_percents=False)
    return converted


def prepare_postgres_query(sql, params=None):
    """
    Prepare SQL statement and bound parameters for Psycopg 3 cursor execution.

    - Converts SQLite ``?`` placeholders safely (and escapes any literal ``%`` in
      SQLite-style queries so clauses like ``LIKE '%foo%' AND id = ?`` work in Psycopg 3).
    - If *sql* uses direct Psycopg placeholders (zero ``?`` placeholders outside quotes/comments),
      leaves existing ``%s``/``%%`` formatting intact.
    - When *params* is an empty sequence ``()`` or ``[]`` and the query has no placeholders,
      passes ``None`` to Psycopg so literal ``%`` characters do not trigger parser errors.
    """
    _, qmark_count = _scan_sql_with_qmarks(sql, convert_qmarks=False, escape_percents=False)
    if qmark_count > 0:
        escape_percents = params is not None
        translated_sql, _ = _scan_sql_with_qmarks(
            sql,
            convert_qmarks=True,
            escape_percents=escape_percents,
        )
        bound_params = tuple(params) if isinstance(params, list) else params
        return translated_sql, bound_params

    if params is not None and not isinstance(params, dict) and len(params) == 0:
        return sql, None

    bound_params = tuple(params) if isinstance(params, list) else params
    return sql, bound_params


class HybridRow:
    """
    Row wrapper mimicking ``sqlite3.Row`` behavior cleanly for Psycopg results:
      - Positional access: ``row[0]``, ``row[-1]``, ``row[1:3]``
      - Named access (case-insensitive fallback): ``row["username"]``
      - Dictionary conversion: ``dict(row)`` returns a plain ``dict`` via ``.keys()``
      - Sequence iteration: ``tuple(row)``, ``list(row)``, ``for v in row:`` iterate values
    """

    __slots__ = ("_columns", "_values", "_col_index", "_lower_index")

    def __init__(self, columns, values):
        self._columns = tuple(columns)
        self._values = tuple(values)
        col_index = {}
        lower_index = {}
        for idx, name in enumerate(self._columns):
            if name not in col_index:
                col_index[name] = idx
            if isinstance(name, str):
                low = name.lower()
                if low not in lower_index:
                    lower_index[low] = idx
        self._col_index = col_index
        self._lower_index = lower_index

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self._values[key]
        if isinstance(key, str):
            idx = self._col_index.get(key)
            if idx is None:
                idx = self._lower_index.get(key.lower())
            if idx is None:
                raise KeyError(key)
            return self._values[idx]
        raise TypeError(f"Row indices must be integers, slices, or column names, not {type(key).__name__}")

    def keys(self):
        return list(self._columns)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self):
        return {col: self._values[idx] for idx, col in enumerate(self._columns)}

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __contains__(self, value):
        return value in self._values

    def __eq__(self, other):
        if isinstance(other, HybridRow):
            return self._columns == other._columns and self._values == other._values
        return NotImplemented

    def __repr__(self):
        return f"HybridRow({self.to_dict()!r})"


class PostgresCompatCursor:
    """Cursor adapter translating SQLite queries and wrapping rows into HybridRow."""

    def __init__(self, raw_cursor):
        self._cursor = raw_cursor

    def _column_names(self):
        desc = self._cursor.description
        if not desc:
            return ()
        return tuple(col.name if hasattr(col, "name") else col[0] for col in desc)

    def _wrap_row(self, row):
        if row is None:
            return None
        if isinstance(row, HybridRow):
            return row
        return HybridRow(self._column_names(), row)

    def execute(self, sql, params=None):
        translated_sql, bound_params = prepare_postgres_query(sql, params)
        self._cursor.execute(translated_sql, bound_params)
        return self

    def executemany(self, sql, seq_of_params):
        translated_sql, _ = prepare_postgres_query(sql, ())
        params_seq = [tuple(p) if isinstance(p, list) else p for p in seq_of_params]
        self._cursor.executemany(translated_sql, params_seq)
        return self

    def fetchone(self):
        return self._wrap_row(self._cursor.fetchone())

    def fetchall(self):
        rows = self._cursor.fetchall()
        if not rows:
            return []
        cols = self._column_names()
        return [r if isinstance(r, HybridRow) else HybridRow(cols, r) for r in rows]

    def fetchmany(self, size=None):
        rows = self._cursor.fetchmany() if size is None else self._cursor.fetchmany(size)
        if not rows:
            return []
        cols = self._column_names()
        return [r if isinstance(r, HybridRow) else HybridRow(cols, r) for r in rows]

    @property
    def description(self):
        return self._cursor.description

    @property
    def rowcount(self):
        return self._cursor.rowcount

    def close(self):
        self._cursor.close()

    def __iter__(self):
        cols = self._column_names()
        for row in self._cursor:
            yield row if isinstance(row, HybridRow) else HybridRow(cols, row)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class PostgresCompatConnection:
    """Connection adapter exposing sqlite3-compatible API over Psycopg 3 connections."""

    backend = "postgresql"

    def __init__(self, raw_conn):
        self._conn = raw_conn

    def cursor(self):
        return PostgresCompatCursor(self._conn.cursor())

    def execute(self, sql, params=None):
        cur = self.cursor()
        cur.execute(sql, params)
        return cur

    def executemany(self, sql, seq_of_params):
        cur = self.cursor()
        cur.executemany(sql, seq_of_params)
        return cur

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()

    @property
    def closed(self):
        return getattr(self._conn, "closed", False)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if exc_type is not None:
                self.rollback()
            else:
                self.commit()
        finally:
            self.close()


def get_postgres_connection(database_url=None, connect_timeout=10):
    """
    Open a new Psycopg 3 PostgreSQL connection wrapped in PostgresCompatConnection.
    Never falls back silently to SQLite if URL validation or connection fails.
    """
    raw_url = database_url if database_url is not None else get_configured_database_url()
    normalized_url = normalize_postgres_url(raw_url)
    raw_conn = psycopg.connect(normalized_url, connect_timeout=connect_timeout)
    return PostgresCompatConnection(raw_conn)
