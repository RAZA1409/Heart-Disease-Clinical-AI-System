"""
Focused Verification Suite: Dual-Database Architecture & Safe PostgreSQL Migration

Tests covered:
1. Default SQLite mode returns native sqlite3.Connection when DATABASE_URL is absent/blank.
2. Existing SQLite schema/operations & admin init remain compatible.
3. PostgreSQL URL detection, postgres:// -> postgresql:// normalization, and URL masking.
4. Lexical SQL placeholder conversion (? -> %s), preserving strings, quotes, comments,
   dollar-quotes, and escaping literal % when parameters are bound.
5. HybridRow positional access, slicing, case-insensitive named access, tuple(), and dict(row).
6. PostgresCompatConnection/Cursor execute/fetchone/fetchall/executemany/commit/rollback/close
   with mocked Psycopg 3 driver.
7. PostgreSQL schema initialization parity (SERIAL PRIMARY KEY, DOUBLE PRECISION, TIMESTAMP)
   and safe idempotent admin insert without silent SQLite fallback on PG failure.
8. Alembic config & offline PostgreSQL DDL generation + online temp SQLite upgrade idempotency.
9. Template & dashboard handling when PostgreSQL TIMESTAMP columns return datetime.datetime.
10. Optional live PostgreSQL integration test (skipped cleanly unless TEST_POSTGRES_URL is set).
"""

import contextlib
import datetime
import io
import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import psycopg
from werkzeug.security import check_password_hash, generate_password_hash

from app import app
import app as app_module
import database
import db_compat


class _FakePsycopgColumn:
    def __init__(self, name):
        self.name = name


class _FakePsycopgCursor:
    def __init__(self, state):
        self._state = state
        self.description = None
        self._rows = []
        self._idx = 0
        self.rowcount = 0
        self.closed = False

    def execute(self, sql, params=None):
        self._state["executed"].append((sql, params))
        norm = " ".join(sql.split()).upper()

        # Simulate query responses needed by init_db() / tests
        if norm.startswith("SELECT ID FROM USERS WHERE USERNAME = %S"):
            username = params[0] if params else None
            match = [u for u in self._state["users"] if u[1] == username]
            self.description = [_FakePsycopgColumn("id")]
            self._rows = [(match[0][0],)] if match else []
        elif norm.startswith("SELECT COUNT(*)"):
            self.description = [_FakePsycopgColumn("cnt")]
            self._rows = [(len(self._state["users"]),)]
        elif norm.startswith("INSERT INTO USERS"):
            if self._state.get("raise_integrity_on_insert"):
                raise psycopg.IntegrityError("duplicate key value violates unique constraint")
            username, password = params[0], params[1]
            existing = any(u[1] == username for u in self._state["users"])
            if not existing:
                next_id = len(self._state["users"]) + 1
                self._state["users"].append((next_id, username, password))
            elif "ON CONFLICT" not in norm:
                raise psycopg.IntegrityError("duplicate key")
            self.description = None
            self._rows = []
        elif norm.startswith("UPDATE USERS SET PASSWORD = %S WHERE USERNAME = %S"):
            new_hash, username = params[0], params[1]
            self._state["users"] = [
                (uid, uname, new_hash if uname == username else upw)
                for (uid, uname, upw) in self._state["users"]
            ]
            self.description = None
            self._rows = []
        else:
            self.description = self._state.get("custom_description")
            self._rows = list(self._state.get("custom_rows", []))
        self._idx = 0

    def executemany(self, sql, seq_of_params):
        for p in seq_of_params:
            self.execute(sql, p)

    def fetchone(self):
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchall(self):
        rest = self._rows[self._idx:]
        self._idx = len(self._rows)
        return list(rest)

    def fetchmany(self, size=None):
        take = 1 if size is None else size
        chunk = self._rows[self._idx:self._idx + take]
        self._idx += len(chunk)
        return list(chunk)

    def close(self):
        self.closed = True

    def __iter__(self):
        return iter(self.fetchall())


class _FakePsycopgConnection:
    def __init__(self, state=None):
        self.state = state if state is not None else {
            "executed": [],
            "users": [],
            "commits": 0,
            "rollbacks": 0,
        }
        self.closed = False

    def cursor(self):
        return _FakePsycopgCursor(self.state)

    def commit(self):
        self.state["commits"] += 1

    def rollback(self):
        self.state["rollbacks"] += 1

    def close(self):
        self.closed = True


class PostgreSQLMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="pg_migration_test_")
        self.test_sqlite = os.path.join(self.temp_dir, "local_sqlite.db")
        self._env_keys = (
            "DATABASE_URL",
            "DATABASE_PATH",
            "RENDER",
            "FLASK_ENV",
            "ADMIN_DEFAULT_PASSWORD",
            "ADMIN_SYNC_ON_STARTUP",
        )
        self._orig_env = {k: os.environ.get(k) for k in self._env_keys}
        self._orig_db_path_attr = database.DATABASE_PATH
        self._orig_testing = app.config.get("TESTING")
        self._orig_csrf = app.config.get("WTF_CSRF_ENABLED")

        os.environ.pop("DATABASE_URL", None)
        os.environ["DATABASE_PATH"] = self.test_sqlite
        database.DATABASE_PATH = self.test_sqlite

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)
        database.DATABASE_PATH = self._orig_db_path_attr
        app.config["TESTING"] = self._orig_testing
        app.config["WTF_CSRF_ENABLED"] = self._orig_csrf
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # 1 & 2. SQLite default returns native sqlite3.Connection and remains compatible
    def test_01_sqlite_default_returns_native_connection_and_initializes(self):
        os.environ.pop("DATABASE_URL", None)
        self.assertFalse(database.is_postgres_enabled())
        self.assertEqual(database.get_db_backend(), "sqlite")

        # Blank whitespace DATABASE_URL must also select SQLite cleanly
        os.environ["DATABASE_URL"] = "   "
        self.assertFalse(database.is_postgres_enabled())
        os.environ.pop("DATABASE_URL", None)

        database.init_db()
        conn = database.get_db_connection()
        try:
            self.assertIsInstance(conn, sqlite3.Connection)
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertTrue({"users", "patients", "diabetes_patients", "breast_cancer_patients"}.issubset(tables))
            admin = conn.execute("SELECT * FROM users WHERE username = ?", ("admin",)).fetchone()
            self.assertIsNotNone(admin)
            self.assertEqual(admin["username"], "admin")
            self.assertEqual(dict(admin)["username"], "admin")
        finally:
            conn.close()

    # 3. PostgreSQL URL detection, normalization & masking
    def test_02_postgres_url_detection_normalization_and_masking(self):
        self.assertTrue(db_compat.is_postgres_url("postgresql://user:pass@localhost:5432/clinical"))
        self.assertTrue(db_compat.is_postgres_url("postgres://user:pass@dpg-host/clinical?sslmode=require"))
        self.assertTrue(db_compat.is_postgres_url("postgresql+psycopg://user:pass@localhost:5432/clinical"))
        self.assertFalse(db_compat.is_postgres_url(""))
        self.assertFalse(db_compat.is_postgres_url("sqlite:///database.db"))
        self.assertFalse(db_compat.is_postgres_url("mysql://user:pass@localhost/db"))

        norm = db_compat.normalize_postgres_url("postgres://u:secret@host:5432/dbname?sslmode=require")
        self.assertEqual(norm, "postgresql://u:secret@host:5432/dbname?sslmode=require")

        sa_url = db_compat.to_sqlalchemy_postgres_url("postgres://u:secret@host:5432/dbname")
        self.assertEqual(sa_url, "postgresql+psycopg://u:secret@host:5432/dbname")

        masked = db_compat.mask_database_url("postgresql://admin_u:SuperSecret99@db.example/prod")
        self.assertNotIn("SuperSecret99", masked)
        self.assertIn("admin_u:***@db.example/prod", masked)

        os.environ["DATABASE_URL"] = "postgres://u:p@localhost:5432/testdb"
        self.assertTrue(database.is_postgres_enabled())
        self.assertEqual(database.get_db_backend(), "postgresql")

    # 4. Placeholder conversion edge cases
    def test_03_sql_placeholder_conversion_preserves_quotes_comments_and_literals(self):
        # Basic multi-parameter query
        self.assertEqual(
            db_compat.convert_qmark_to_pyformat("SELECT * FROM users WHERE username = ? AND id = ?"),
            "SELECT * FROM users WHERE username = %s AND id = %s",
        )

        # Single-quoted strings, doubled quotes, and PostgreSQL E'...' strings
        sql_quotes = "SELECT '?', 'O''Reilly?', E'what\\'s ?' FROM patients WHERE patient_id = ? AND age > ?"
        self.assertEqual(
            db_compat.convert_qmark_to_pyformat(sql_quotes),
            "SELECT '?', 'O''Reilly?', E'what\\'s ?' FROM patients WHERE patient_id = %s AND age > %s",
        )

        # Double-quoted identifiers
        self.assertEqual(
            db_compat.convert_qmark_to_pyformat('SELECT "what?" FROM patients WHERE patient_id = ?'),
            'SELECT "what?" FROM patients WHERE patient_id = %s',
        )

        # Line comments & nested block comments
        sql_comments = (
            "SELECT id -- ignore ? inside line comment\n"
            "/* outer comment ? /* nested comment ? */ still comment ? */ "
            "FROM patients WHERE patient_id = ?"
        )
        self.assertEqual(
            db_compat.convert_qmark_to_pyformat(sql_comments),
            "SELECT id -- ignore ? inside line comment\n"
            "/* outer comment ? /* nested comment ? */ still comment ? */ "
            "FROM patients WHERE patient_id = %s",
        )

        # Dollar-quoted literals
        sql_dollar = "SELECT $tag$preserve ? here$tag$, $$another ?$$ FROM patients WHERE patient_id = ?"
        self.assertEqual(
            db_compat.convert_qmark_to_pyformat(sql_dollar),
            "SELECT $tag$preserve ? here$tag$, $$another ?$$ FROM patients WHERE patient_id = %s",
        )

        # Psycopg execution preparation: escapes literal % when params exist on SQLite-style SQL
        prepared_sql, bound = db_compat.prepare_postgres_query(
            "SELECT * FROM patients WHERE patient_name LIKE '%John%' AND age >= ?",
            [30],
        )
        self.assertEqual(
            prepared_sql,
            "SELECT * FROM patients WHERE patient_name LIKE '%%John%%' AND age >= %s",
        )
        self.assertEqual(bound, (30,))

        # No placeholders with empty params passes None so Psycopg won't parse % literals
        no_ph_sql, no_ph_params = db_compat.prepare_postgres_query(
            "SELECT * FROM patients WHERE patient_name LIKE '%100%'",
            (),
        )
        self.assertEqual(no_ph_sql, "SELECT * FROM patients WHERE patient_name LIKE '%100%'")
        self.assertIsNone(no_ph_params)

    # 5, 6 & 7. HybridRow positional access, named access, dict(row), iteration
    def test_04_hybrid_row_supports_positional_named_and_dict_access(self):
        row = db_compat.HybridRow(["id", "username", "risk_level"], (7, "admin", "LOW"))

        # Positional & slicing
        self.assertEqual(row[0], 7)
        self.assertEqual(row[1], "admin")
        self.assertEqual(row[-1], "LOW")
        self.assertEqual(row[1:3], ("admin", "LOW"))
        self.assertEqual(len(row), 3)
        self.assertEqual(tuple(row), (7, "admin", "LOW"))
        with self.assertRaises(IndexError):
            _ = row[9]

        # Named access (exact + case-insensitive matching sqlite3.Row)
        self.assertEqual(row["id"], 7)
        self.assertEqual(row["username"], "admin")
        self.assertEqual(row["USERNAME"], "admin")
        self.assertEqual(row["risk_level"], "LOW")
        with self.assertRaises(KeyError):
            _ = row["missing_col"]

        # dict(row) compatibility & keys()
        as_dict = dict(row)
        self.assertIs(type(as_dict), dict)
        self.assertEqual(as_dict, {"id": 7, "username": "admin", "risk_level": "LOW"})
        self.assertEqual(row.keys(), ["id", "username", "risk_level"])

        # Duplicate column names prioritize first occurrence (matches sqlite3.Row)
        dup_row = db_compat.HybridRow(["id", "id"], (10, 20))
        self.assertEqual(dup_row[0], 10)
        self.assertEqual(dup_row[1], 20)
        self.assertEqual(dup_row["id"], 10)

    # 8a. PostgresCompatConnection & Cursor full method contract with mocked Psycopg 3
    def test_05_postgres_compat_connection_and_cursor_operations(self):
        fake_raw = _FakePsycopgConnection({
            "executed": [],
            "users": [(1, "admin", "hashed_pw")],
            "commits": 0,
            "rollbacks": 0,
            "custom_description": [_FakePsycopgColumn("patient_id"), _FakePsycopgColumn("probability")],
            "custom_rows": [("PID101", 42.5), ("PID102", 88.1)],
        })

        compat = db_compat.PostgresCompatConnection(fake_raw)
        cur = compat.cursor()
        ret = cur.execute("SELECT patient_id, probability FROM patients WHERE risk_level = ?", ("HIGH",))
        self.assertIs(ret, cur)

        first = cur.fetchone()
        self.assertIsInstance(first, db_compat.HybridRow)
        self.assertEqual(first[0], "PID101")
        self.assertEqual(first["probability"], 42.5)
        self.assertEqual(dict(first), {"patient_id": "PID101", "probability": 42.5})

        remaining = cur.fetchall()
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["patient_id"], "PID102")

        compat.commit()
        compat.rollback()
        cur.close()
        compat.close()

        self.assertEqual(fake_raw.state["commits"], 1)
        self.assertEqual(fake_raw.state["rollbacks"], 1)
        self.assertTrue(fake_raw.closed)
        self.assertEqual(
            fake_raw.state["executed"][0],
            ("SELECT patient_id, probability FROM patients WHERE risk_level = %s", ("HIGH",)),
        )

    # 8b. PostgreSQL DDL parity & init_db() execution against mocked Psycopg 3
    def test_06_postgres_schema_ddl_and_init_db_behavior(self):
        pg_ddl_all = "\n".join(database.POSTGRES_SCHEMA_STATEMENTS)
        for expected_table in ("users", "patients", "diabetes_patients", "breast_cancer_patients"):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {expected_table}", pg_ddl_all)

        self.assertIn("id SERIAL PRIMARY KEY", pg_ddl_all)
        self.assertNotIn("AUTOINCREMENT", pg_ddl_all)
        self.assertIn("DOUBLE PRECISION", pg_ddl_all)
        self.assertIn("TIMESTAMP DEFAULT CURRENT_TIMESTAMP", pg_ddl_all)
        self.assertNotIn("DATETIME DEFAULT CURRENT_TIMESTAMP", pg_ddl_all)
        self.assertIn("username TEXT NOT NULL,", pg_ddl_all)
        self.assertIn("CONSTRAINT uq_users_username UNIQUE (username)", pg_ddl_all)

        # Ensure Postgres DDL column list matches SQLite DDL column list identically per table
        sqlite_cols = {
            name: {c.name for c in self._extract_sql_cols(ddl)}
            for name, ddl in zip(
                ("users", "patients", "diabetes_patients", "breast_cancer_patients"),
                database.SQLITE_SCHEMA_STATEMENTS,
            )
        }
        pg_cols = {
            name: {c.name for c in self._extract_sql_cols(ddl)}
            for name, ddl in zip(
                ("users", "patients", "diabetes_patients", "breast_cancer_patients"),
                database.POSTGRES_SCHEMA_STATEMENTS,
            )
        }
        self.assertEqual(sqlite_cols, pg_cols)

        # Mock psycopg.connect to run init_db() end-to-end in PostgreSQL mode
        shared_state = {"executed": [], "users": [], "commits": 0, "rollbacks": 0}
        os.environ["DATABASE_URL"] = "postgres://pgtest:pw@localhost:5432/clinical_ai_test"
        os.environ["ADMIN_DEFAULT_PASSWORD"] = "PgAdminInit2026!"

        with patch("db_compat.psycopg.connect", side_effect=lambda *a, **kw: _FakePsycopgConnection(shared_state)) as mock_conn:
            database.init_db()
            self.assertEqual(mock_conn.call_args.args[0], "postgresql://pgtest:pw@localhost:5432/clinical_ai_test")

        # Verify 4 CREATE TABLE statements executed, ON CONFLICT used for admin insert, and password hashed
        sqls = [entry[0] for entry in shared_state["executed"]]
        self.assertEqual(sum(1 for s in sqls if "CREATE TABLE IF NOT EXISTS" in s), 4)
        self.assertTrue(any("ON CONFLICT (username) DO NOTHING" in s for s in sqls))
        self.assertEqual(len(shared_state["users"]), 1)
        self.assertEqual(shared_state["users"][0][1], "admin")
        self.assertTrue(check_password_hash(shared_state["users"][0][2], "PgAdminInit2026!"))

        # Verify simulated Psycopg IntegrityError handles rollback cleanly without aborting
        shared_state_race = {"executed": [], "users": [], "commits": 0, "rollbacks": 0, "raise_integrity_on_insert": True}
        with patch("db_compat.psycopg.connect", side_effect=lambda *a, **kw: _FakePsycopgConnection(shared_state_race)):
            database.init_db()
        self.assertGreaterEqual(shared_state_race["rollbacks"], 1)

    @staticmethod
    def _extract_sql_cols(ddl):
        class _Col:
            def __init__(self, name):
                self.name = name

        inner = ddl[ddl.index("(") + 1:ddl.rindex(")")]
        cols = []
        for line in inner.splitlines():
            line = line.strip().rstrip(",")
            if not line or line.upper().startswith(("PRIMARY KEY", "UNIQUE", "CONSTRAINT", "FOREIGN KEY")):
                continue
            cols.append(_Col(line.split()[0]))
        return cols

    # 9. Database errors / invalid DATABASE_URL MUST NOT fall back silently to SQLite
    def test_07_database_errors_do_not_silently_fallback_to_sqlite(self):
        # Remove local SQLite file first so we can assert it is NEVER created as fallback
        self.assertFalse(os.path.exists(self.test_sqlite))

        # 1) Invalid non-PostgreSQL scheme
        os.environ["DATABASE_URL"] = "mysql://user:pass@localhost:3306/bad"
        with self.assertRaises(ValueError):
            database.get_db_connection()
        self.assertFalse(os.path.exists(self.test_sqlite), "Invalid DATABASE_URL must not fall back to SQLite")

        # 2) Valid PG URL whose connection fails
        os.environ["DATABASE_URL"] = "postgresql://user:pass@unreachable-host:5432/db"
        with patch("db_compat.psycopg.connect", side_effect=psycopg.OperationalError("connection refused")):
            with self.assertRaises(psycopg.OperationalError):
                database.get_db_connection()
            with self.assertRaises(psycopg.OperationalError):
                database.init_db()
        self.assertFalse(os.path.exists(self.test_sqlite), "PostgreSQL error must never create or fall back to SQLite")

    # Alembic offline PostgreSQL DDL generation & online SQLite idempotency
    def test_08_alembic_offline_postgresql_ddl_and_online_idempotency(self):
        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ini_path = os.path.join(proj_root, "alembic.ini")
        self.assertTrue(os.path.exists(ini_path))

        # Generate offline SQL targeting PostgreSQL without touching any live server
        os.environ["DATABASE_URL"] = "postgres://alembic_user:pw@localhost:5432/alembic_offline"
        buf = io.StringIO()
        cfg = AlembicConfig(ini_path, stdout=buf)
        with contextlib.redirect_stdout(buf):
            alembic_command.upgrade(cfg, "head", sql=True)
        generated_sql = buf.getvalue()

        for table in ("users", "patients", "diabetes_patients", "breast_cancer_patients"):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table}", generated_sql)
        self.assertIn("SERIAL", generated_sql)
        self.assertIn("DOUBLE PRECISION", generated_sql)
        self.assertIn("uq_users_username", generated_sql)

        # Online Alembic run on pre-initialized temp SQLite DB preserves existing data cleanly
        os.environ.pop("DATABASE_URL", None)
        database.init_db()
        conn = sqlite3.connect(self.test_sqlite)
        conn.execute(
            "INSERT INTO patients (patient_id, patient_name, age, probability, risk_level) VALUES (?, ?, ?, ?, ?)",
            ("PID_ALEMBIC_KEEP", "Preserved Patient", 50, 12.5, "LOW"),
        )
        conn.commit()
        conn.close()

        cfg_online = AlembicConfig(ini_path)
        alembic_command.upgrade(cfg_online, "head")

        conn2 = sqlite3.connect(self.test_sqlite)
        row = conn2.execute("SELECT patient_name FROM patients WHERE patient_id = ?", ("PID_ALEMBIC_KEEP",)).fetchone()
        version_row = conn2.execute("SELECT version_num FROM alembic_version").fetchone()
        conn2.close()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], "Preserved Patient")
        self.assertEqual(version_row[0], "0001_initial_schema")

    # App & template timestamp safety when rows come from PostgreSQL (datetime.datetime)
    def test_09_app_routes_handle_postgres_datetime_timestamps(self):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        ts = datetime.datetime(2026, 12, 6, 14, 30, 45, 123456)

        bc_cols = [
            "id", "patient_id", "patient_name", "age",
            "mean_radius", "mean_texture", "mean_perimeter", "mean_area",
            "mean_smoothness", "mean_compactness", "mean_concavity", "mean_concave_points",
            "mean_symmetry", "mean_fractal_dimension",
            "radius_error", "texture_error", "perimeter_error", "area_error",
            "smoothness_error", "compactness_error", "concavity_error", "concave_points_error",
            "symmetry_error", "fractal_dimension_error",
            "worst_radius", "worst_texture", "worst_perimeter", "worst_area",
            "worst_smoothness", "worst_compactness", "worst_concavity", "worst_concave_points",
            "worst_symmetry", "worst_fractal_dimension",
            "result", "probability", "risk_level", "timestamp",
        ]
        bc_vals = [1, "BCP_PG_TS_1", "Pg Cytology Subject", 48] + [1.0] * 30 + ["Benign", 15.2, "LOW", ts]
        bc_row = db_compat.HybridRow(bc_cols, bc_vals)

        diab_cols = [
            "id", "patient_id", "patient_name", "age", "pregnancies",
            "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "dpf",
            "result", "probability", "risk_level", "timestamp",
        ]
        diab_row = db_compat.HybridRow(
            diab_cols,
            [1, "DPID_PG_TS_1", "Pg Diabetes Subject", 45, 1, 110.0, 75.0, 20.0, 80.0, 24.5, 0.3, "Absent", 22.0, "LOW", ts],
        )

        heart_row = db_compat.HybridRow(
            ["id", "patient_id", "patient_name", "age", "result", "probability", "risk_level", "timestamp"],
            [1, "PID_PG_TS_1", "Pg Heart Subject", 52, "Absent", 18.0, "LOW", ts],
        )

        class _RoutingFakeConn:
            def execute(self, sql, params=None):
                cur = MagicMock()
                upper = sql.upper()
                if "FROM BREAST_CANCER_PATIENTS" in upper:
                    cur.fetchall.return_value = [bc_row]
                    cur.fetchone.return_value = bc_row
                elif "FROM DIABETES_PATIENTS" in upper:
                    cur.fetchall.return_value = [diab_row]
                    cur.fetchone.return_value = diab_row
                elif "FROM PATIENTS" in upper:
                    cur.fetchall.return_value = [heart_row]
                    cur.fetchone.return_value = heart_row
                else:
                    cur.fetchall.return_value = []
                    cur.fetchone.return_value = None
                return cur

            def close(self):
                pass

        client = app.test_client()
        with client.session_transaction() as sess:
            sess["user"] = "admin"
            sess["csrf_token"] = "valid_csrf_token"

        with patch("app.get_db_connection", side_effect=lambda: _RoutingFakeConn()):
            for route in (
                "/dashboard",
                "/breast_cancer/history",
                "/breast_cancer/patient/BCP_PG_TS_1",
                "/diabetes/patient/DPID_PG_TS_1",
                "/analytics/diabetes",
            ):
                res = client.get(route)
                self.assertEqual(res.status_code, 200, f"Route {route} failed on PG datetime timestamp")
                self.assertIn("2026-12-06 14:30", res.get_data(as_text=True))

    # 10. Live PostgreSQL integration test against a SEPARATE test PostgreSQL database only
    @unittest.skipUnless(
        os.getenv("TEST_POSTGRES_URL"),
        "Live PostgreSQL server not configured (set TEST_POSTGRES_URL to execute against a separate test DB)",
    )
    def test_10_live_postgres_integration_if_configured(self):
        test_pg_url = os.environ["TEST_POSTGRES_URL"]
        os.environ["DATABASE_URL"] = test_pg_url
        os.environ["ADMIN_DEFAULT_PASSWORD"] = "LivePgTestPass2026!"

        database.init_db()
        conn = database.get_db_connection()
        try:
            self.assertEqual(getattr(conn, "backend", None), "postgresql")
            row = conn.execute("SELECT username FROM users WHERE username = ?", ("admin",)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], "admin")
            self.assertEqual(row["username"], "admin")
            self.assertEqual(dict(row)["username"], "admin")
        finally:
            conn.close()


class PostgresAuditRemediationTests(unittest.TestCase):
    """Focused regression tests for the 6 PostgreSQL migration audit fixes."""

    def setUp(self):
        import tempfile

        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "audit_fixes.db")
        self._orig_env = {
            key: os.environ.get(key)
            for key in ("DATABASE_URL", "DB_BACKEND", "DATABASE_PATH", "ADMIN_PASSWORD")
        }
        self._orig_testing = app.config.get("TESTING")
        os.environ.pop("DATABASE_URL", None)
        os.environ["DB_BACKEND"] = "sqlite"
        os.environ["DATABASE_PATH"] = self.db_path
        database.init_db()
        app.config["TESTING"] = True

    def tearDown(self):
        try:
            for key, value in self._orig_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        finally:
            if self._orig_testing is None:
                app.config.pop("TESTING", None)
            else:
                app.config["TESTING"] = self._orig_testing
            self.tmp_dir.cleanup()

    def _logged_in_client(self):
        client = app.test_client()
        with client.session_transaction() as sess:
            sess["user"] = "admin"
            sess["csrf_token"] = "test-csrf-token"
        return client

    def test_postgres_username_constraint_matches_alembic(self):
        users_ddl = database.POSTGRES_SCHEMA_STATEMENTS[0]
        self.assertIn("CONSTRAINT uq_users_username UNIQUE (username)", users_ddl)

        with open("alembic/versions/0001_initial_schema.py", "r", encoding="utf-8") as fh:
            migration_src = fh.read()
        with open("alembic/env.py", "r", encoding="utf-8") as fh:
            env_src = fh.read()

        self.assertIn('sa.UniqueConstraint("username", name="uq_users_username")', migration_src)
        self.assertIn('sa.UniqueConstraint("username", name="uq_users_username")', env_src)

    def test_init_db_acquires_and_unlocks_postgres_advisory_lock(self):
        executed = []
        tx_state = {"rollbacks": 0, "commits": 0, "closed": 0}

        class _FakePgCursor:
            def execute(self, sql, params=None):
                executed.append((sql.strip(), params))
                return self

            def fetchone(self):
                return (1,)

            def fetchall(self):
                return []

        class _FakePgConn:
            backend = "postgresql"

            def __init__(self):
                self._cursor = _FakePgCursor()

            def cursor(self):
                return self._cursor

            def execute(self, sql, params=None):
                return self._cursor.execute(sql, params)

            def rollback(self):
                tx_state["rollbacks"] += 1

            def commit(self):
                tx_state["commits"] += 1

            def close(self):
                tx_state["closed"] += 1

        fake_conn = _FakePgConn()
        with unittest.mock.patch("database.get_db_connection", return_value=fake_conn):
            database.init_db()

        sql_list = [sql for sql, _ in executed]
        lock_idx = sql_list.index("SELECT pg_advisory_lock(?)")
        first_ddl_idx = next(idx for idx, s in enumerate(sql_list) if "CREATE TABLE IF NOT EXISTS" in s)
        unlock_idx = sql_list.index("SELECT pg_advisory_unlock(?)")
        self.assertLess(lock_idx, first_ddl_idx)
        self.assertGreater(unlock_idx, first_ddl_idx)
        self.assertEqual(executed[lock_idx][1], (database.POSTGRES_INIT_DB_LOCK_ID,))
        self.assertEqual(executed[unlock_idx][1], (database.POSTGRES_INIT_DB_LOCK_ID,))
        self.assertEqual(tx_state["closed"], 1)

        # Also verify lock is unlocked after rollback even if DDL raises mid-init
        executed.clear()
        tx_state.update({"rollbacks": 0, "commits": 0, "closed": 0})

        class _FailingPgCursor(_FakePgCursor):
            def execute(self, sql, params=None):
                executed.append((sql.strip(), params))
                if "CREATE TABLE IF NOT EXISTS" in sql:
                    raise RuntimeError("simulated ddl error")
                return self

        class _FailingPgConn(_FakePgConn):
            def __init__(self):
                self._cursor = _FailingPgCursor()

        with unittest.mock.patch("database.get_db_connection", return_value=_FailingPgConn()):
            with self.assertRaises(RuntimeError):
                database.init_db()

        self.assertTrue(any(sql == "SELECT pg_advisory_lock(?)" for sql, _ in executed))
        self.assertTrue(any(sql == "SELECT pg_advisory_unlock(?)" for sql, _ in executed))
        self.assertGreaterEqual(tx_state["rollbacks"], 1)
        self.assertEqual(tx_state["closed"], 1)

    def test_init_db_sqlite_does_not_call_pg_advisory_lock(self):
        executed = []
        orig_sqlite = database.get_db_connection()
        orig_sqlite.close()

        class _TrackedSqliteConn:
            backend = "sqlite"

            def __init__(self, inner):
                self._inner = inner

            def cursor(self):
                outer = self

                class _Cur:
                    def __init__(self, real_cur):
                        self._real_cur = real_cur

                    def execute(self, sql, params=()):
                        executed.append(sql)
                        return self._real_cur.execute(sql, params)

                    def fetchone(self):
                        return self._real_cur.fetchone()

                    def fetchall(self):
                        return self._real_cur.fetchall()

                return _Cur(self._inner.cursor())

            def commit(self):
                return self._inner.commit()

            def rollback(self):
                return self._inner.rollback()

            def close(self):
                return self._inner.close()

        real_conn = database.get_db_connection()
        with unittest.mock.patch("database.get_db_connection", return_value=_TrackedSqliteConn(real_conn)):
            database.init_db()

        self.assertFalse(any("pg_advisory" in s for s in executed))

    def test_dashboard_rollback_recovers_from_aborted_pg_transaction_and_closes_routes(self):
        import datetime

        state = {"aborted": False, "rollbacks": 0, "closed": 0}

        class _Cursor:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

            def fetchone(self):
                return self._rows[0] if self._rows else None

        class _AbortedPgEmulatingConn:
            def execute(self, sql, params=None):
                if state["aborted"]:
                    raise RuntimeError("InFailedSqlTransaction: current transaction is aborted")
                if "FROM patients" in sql:
                    state["aborted"] = True
                    raise RuntimeError("simulated missing relation or timeout")
                if "FROM diabetes_patients" in sql:
                    return _Cursor([
                        {
                            "id": 1,
                            "patient_id": "DPID_RECOVER_01",
                            "patient_name": "Recovered Diabetes",
                            "risk_level": "HIGH",
                            "probability": 81.2,
                            "result": "Present",
                            "timestamp": datetime.datetime(2026, 12, 6, 10, 15, 30, 123456),
                        }
                    ])
                return _Cursor([])

            def rollback(self):
                state["aborted"] = False
                state["rollbacks"] += 1

            def commit(self):
                pass

            def close(self):
                state["closed"] += 1

        client = self._logged_in_client()
        with unittest.mock.patch("app.get_db_connection", return_value=_AbortedPgEmulatingConn()):
            resp = client.get("/dashboard?format=json")

        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["platform_counts"]["heart"], 0)
        self.assertEqual(payload["platform_counts"]["diabetes"], 1)
        self.assertEqual(state["rollbacks"], 1)
        self.assertEqual(state["closed"], 1)

        # Verify rollback & close on write route exception (delete)
        del_state = {"rollbacks": 0, "closed": 0}

        class _FailingWriteConn:
            def execute(self, sql, params=None):
                raise RuntimeError("write failed")

            def rollback(self):
                del_state["rollbacks"] += 1

            def commit(self):
                pass

            def close(self):
                del_state["closed"] += 1

        prev_propagate = app.config.get("PROPAGATE_EXCEPTIONS")
        app.config["PROPAGATE_EXCEPTIONS"] = True
        try:
            with unittest.mock.patch("app.get_db_connection", return_value=_FailingWriteConn()):
                with self.assertRaises(RuntimeError):
                    client.post("/delete/PID_NONE", data={"csrf_token": "test-csrf-token"})
        finally:
            app.config["PROPAGATE_EXCEPTIONS"] = prev_propagate

        self.assertEqual(del_state["rollbacks"], 1)
        self.assertEqual(del_state["closed"], 1)

    def test_postgres_datetime_formatting_across_analytics_history_and_detail(self):
        import datetime

        pg_dt = datetime.datetime(2026, 12, 6, 14, 32, 10, 987654)
        expected_ts = "2026-12-06 14:32:10"

        class _PgCursor:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

            def fetchone(self):
                return self._rows[0] if self._rows else None

        heart_row = {
            "id": 1,
            "patient_id": "PID_PG_TS_1",
            "patient_name": "Ada Lovelace",
            "age": 54,
            "sex": 0,
            "cp": 2,
            "trestbps": 130,
            "chol": 210,
            "fbs": 0,
            "restecg": 0,
            "thalach": 160,
            "exang": 0,
            "oldpeak": 0.8,
            "slope": 2,
            "ca": 0,
            "thal": 3,
            "result": "Absent",
            "probability": 22.5,
            "risk_level": "LOW",
            "timestamp": pg_dt,
        }
        diabetes_row = {
            "id": 2,
            "patient_id": "DPID_PG_TS_1",
            "patient_name": "Grace Hopper",
            "age": 48,
            "pregnancies": 2,
            "glucose": 155.0,
            "blood_pressure": 82.0,
            "skin_thickness": 22.0,
            "insulin": 110.0,
            "bmi": 28.4,
            "dpf": 0.45,
            "result": "Present",
            "probability": 68.0,
            "risk_level": "HIGH",
            "timestamp": pg_dt,
        }
        cancer_row = {col: 1.0 for col in app_module.breast_cancer_feature_columns}
        cancer_row.update({
            "id": 3,
            "patient_id": "BCP_PG_TS_1",
            "patient_name": "Marie Curie",
            "age": 51,
            "result": "Benign",
            "probability": 12.0,
            "risk_level": "LOW",
            "timestamp": pg_dt,
        })

        class _FakeDatetimeConn:
            def execute(self, sql, params=None):
                if "FROM diabetes_patients" in sql:
                    return _PgCursor([diabetes_row])
                if "FROM breast_cancer_patients" in sql:
                    return _PgCursor([cancer_row])
                return _PgCursor([heart_row])

            def rollback(self):
                pass

            def close(self):
                pass

        client = self._logged_in_client()
        with unittest.mock.patch("app.get_db_connection", return_value=_FakeDatetimeConn()):
            for path in (
                "/analytics/heart?format=json",
                "/analytics/diabetes?format=json",
                "/analytics/breast_cancer?format=json",
            ):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200)
                recent = resp.get_json()["patient_stats"]["recent_patients"]
                self.assertEqual(len(recent), 1)
                self.assertEqual(recent[0]["timestamp"], expected_ts)

            for html_path in (
                "/analytics/heart",
                "/analytics/breast_cancer",
                "/history",
                "/diabetes/history",
                "/patient/PID_PG_TS_1",
            ):
                resp = client.get(html_path)
                self.assertEqual(resp.status_code, 200)
                body = resp.get_data(as_text=True)
                self.assertIn(expected_ts, body)
                self.assertNotIn("987654", body)
                self.assertNotIn("GMT", body)

    def test_dashboard_deterministic_ordering_with_out_of_order_and_null_timestamps(self):
        conn = database.get_db_connection()
        try:
            # Insert newer timestamp first, NULL timestamp second, older timestamp last
            conn.execute(
                """
                INSERT INTO patients (
                    patient_id, patient_name, age, sex, cp, trestbps, chol, fbs,
                    restecg, thalach, exang, oldpeak, slope, ca, thal,
                    result, probability, risk_level, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("PID_ORD_NEWEST", "Newest High", 62, 1, 4, 150, 260, 0, 2, 130, 1, 2.2, 2, 2, 7, "Present", 88.0, "HIGH", "2026-12-06 12:00:00"),
            )
            conn.execute(
                """
                INSERT INTO patients (
                    patient_id, patient_name, age, sex, cp, trestbps, chol, fbs,
                    restecg, thalach, exang, oldpeak, slope, ca, thal,
                    result, probability, risk_level, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("PID_ORD_NULL", "Null Timestamp", 45, 0, 2, 120, 190, 0, 0, 165, 0, 0.2, 1, 0, 3, "Absent", 12.0, "LOW", None),
            )
            conn.execute(
                """
                INSERT INTO patients (
                    patient_id, patient_name, age, sex, cp, trestbps, chol, fbs,
                    restecg, thalach, exang, oldpeak, slope, ca, thal,
                    result, probability, risk_level, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("PID_ORD_OLDEST", "Oldest High", 60, 1, 4, 145, 250, 0, 2, 135, 1, 1.8, 2, 1, 7, "Present", 79.0, "HIGH", "2026-12-01 08:00:00"),
            )
            conn.commit()
        finally:
            conn.close()

        client = self._logged_in_client()
        json_resp = client.get("/dashboard?format=json")
        self.assertEqual(json_resp.status_code, 200)
        recent = json_resp.get_json()["recent_assessments"]
        self.assertEqual(
            [item["patient_id"] for item in recent],
            ["PID_ORD_NEWEST", "PID_ORD_OLDEST", "PID_ORD_NULL"],
        )

        captured_ctx = {}
        orig_render = app_module.render_template

        def _capture_render(template_name, **context):
            if template_name == "dashboard.html":
                captured_ctx.update(context)
            return orig_render(template_name, **context)

        with unittest.mock.patch("app.render_template", side_effect=_capture_render):
            html_resp = client.get("/dashboard")
        self.assertEqual(html_resp.status_code, 200)
        html = html_resp.get_data(as_text=True)
        self.assertIn("2026-12-06 12:00:00", html)
        self.assertLess(html.index("PID_ORD_NEWEST"), html.index("PID_ORD_OLDEST"))
        self.assertLess(html.index("PID_ORD_OLDEST"), html.index("PID_ORD_NULL"))
        self.assertEqual(captured_ctx["last_timestamp"], "2026-12-06 12:00:00")
        self.assertEqual(captured_ctx["top_patient"], "Newest High")
        self.assertEqual([r["patient_id"] for r in captured_ctx["recent"]], ["PID_ORD_NEWEST", "PID_ORD_OLDEST", "PID_ORD_NULL"])
        self.assertEqual(captured_ctx["trend_labels"], ["", "2026-12-01 08:00:00", "2026-12-06 12:00:00"])

    def test_strict_integer_validation_rejects_fractional_int_inputs_and_preserves_valid_inputs(self):
        client = self._logged_in_client()
        valid_form = {
            "csrf_token": "test-csrf-token",
            "patient_name": "Int Check Patient",
            "age": "54",
            "sex": "Male",
            "cp": "Typical Angina",
            "trestbps": "130",
            "chol": "220",
            "fbs": "No",
            "restecg": "Normal",
            "thalach": "155",
            "exang": "No",
            "oldpeak": "1.4",
            "slope": "Upsloping",
            "ca": "1",
            "thal": "Normal",
        }

        # Fractional age must fail with 400 before model inference or DB insert
        bad_age = dict(valid_form, age="50.7")
        with unittest.mock.patch.object(app_module.model, "predict_proba") as mock_proba, \
                unittest.mock.patch("app.get_db_connection") as mock_db:
            resp = client.post("/predict", data=bad_age)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("whole integer", resp.get_data(as_text=True))
        mock_proba.assert_not_called()
        mock_db.assert_not_called()

        # Fractional ca must also fail with 400 without inference/insert
        bad_ca = dict(valid_form, ca="1.5")
        with unittest.mock.patch.object(app_module.model, "predict_proba") as mock_proba, \
                unittest.mock.patch("app.get_db_connection") as mock_db:
            resp = client.post("/predict", data=bad_ca)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("whole integer", resp.get_data(as_text=True))
        mock_proba.assert_not_called()
        mock_db.assert_not_called()

        # NaN oldpeak must be rejected
        bad_oldpeak = dict(valid_form, oldpeak="nan")
        resp = client.post("/predict", data=bad_oldpeak)
        self.assertEqual(resp.status_code, 400)

        # Whole-number string floats ("54.0", "1.0") + continuous oldpeak ("1.4") succeed and store exact ints
        whole_float_form = dict(valid_form, age="54.0", ca="1.0", oldpeak="1.4")
        ok_resp = client.post("/predict", data=whole_float_form)
        self.assertEqual(ok_resp.status_code, 200)

        conn = database.get_db_connection()
        try:
            row = conn.execute(
                "SELECT age, ca, oldpeak FROM patients WHERE patient_name = ?",
                ("Int Check Patient",),
            ).fetchone()
        finally:
            conn.close()
        self.assertIsNotNone(row)
        self.assertEqual(row["age"], 54)
        self.assertEqual(row["ca"], 1)
        self.assertAlmostEqual(row["oldpeak"], 1.4, places=2)

        # Diabetes & breast cancer fractional integer rejection
        diab_bad = {
            "csrf_token": "test-csrf-token",
            "patient_name": "Diab Bad Int",
            "age": "45.7",
            "pregnancies": "2",
            "glucose": "120",
            "blood_pressure": "80",
            "skin_thickness": "20",
            "insulin": "90",
            "bmi": "25.5",
            "dpf": "0.5",
        }
        self.assertEqual(client.post("/diabetes/predict", data=diab_bad).status_code, 400)

        bc_bad = {col: "1.0" for col in app_module.breast_cancer_feature_columns}
        bc_bad.update({
            "csrf_token": "test-csrf-token",
            "patient_name": "BC Bad Int",
            "age": "51.3",
        })
        self.assertEqual(client.post("/breast_cancer/predict", data=bc_bad).status_code, 400)

    def test_rollback_failure_preserves_original_exception_and_closes_connection(self):
        class _PrimaryError(RuntimeError):
            pass

        class _RollbackFailedConn:
            def __init__(self, fail_on_execute=True):
                self.closed = 0
                self.rollback_attempts = 0
                self._fail_on_execute = fail_on_execute

            def cursor(self):
                return self

            def execute(self, sql, params=None):
                if self._fail_on_execute:
                    raise _PrimaryError("primary sql failure")
                return self

            def fetchone(self):
                return None

            def fetchall(self):
                return []

            def commit(self):
                raise _PrimaryError("primary commit failure")

            def rollback(self):
                self.rollback_attempts += 1
                raise RuntimeError("secondary rollback failure")

            def close(self):
                self.closed += 1

        client = self._logged_in_client()
        prev_propagate = app.config.get("PROPAGATE_EXCEPTIONS")
        app.config["PROPAGATE_EXCEPTIONS"] = True
        try:
            # 1) Write route (/delete) must re-raise original _PrimaryError even if rollback raises, and still close
            write_conn = _RollbackFailedConn(fail_on_execute=True)
            with patch("app.get_db_connection", return_value=write_conn):
                with self.assertRaises(_PrimaryError) as ctx:
                    client.post("/delete/PID_NONE", data={"csrf_token": "test-csrf-token"})
            self.assertIn("primary sql failure", str(ctx.exception))
            self.assertEqual(write_conn.rollback_attempts, 1)
            self.assertEqual(write_conn.closed, 1)

            # 2) Write route (/predict) commit failure with failing rollback preserves primary error and closes
            predict_conn = _RollbackFailedConn(fail_on_execute=False)
            valid_form = {
                "csrf_token": "test-csrf-token",
                "patient_name": "Rollback Safe",
                "age": "54",
                "sex": "Male",
                "cp": "Typical Angina",
                "trestbps": "130",
                "chol": "220",
                "fbs": "No",
                "restecg": "Normal",
                "thalach": "155",
                "exang": "No",
                "oldpeak": "1.2",
                "slope": "Upsloping",
                "ca": "1",
                "thal": "Normal",
            }
            with patch("app.get_db_connection", return_value=predict_conn):
                with self.assertRaises(_PrimaryError) as ctx:
                    client.post("/predict", data=valid_form)
            self.assertIn("primary commit failure", str(ctx.exception))
            self.assertEqual(predict_conn.rollback_attempts, 1)
            self.assertEqual(predict_conn.closed, 1)
        finally:
            app.config["PROPAGATE_EXCEPTIONS"] = prev_propagate

        # 3) Analytics/Dashboard degraded read paths survive failing rollback and still close cleanly
        dash_conn = _RollbackFailedConn(fail_on_execute=True)
        with patch("app.get_db_connection", return_value=dash_conn):
            dash_res = client.get("/dashboard?format=json")
        self.assertEqual(dash_res.status_code, 200)
        self.assertEqual(dash_res.get_json()["total_platform_patients"], 0)
        self.assertEqual(dash_conn.rollback_attempts, 3)
        self.assertEqual(dash_conn.closed, 1)

        analytics_conn = _RollbackFailedConn(fail_on_execute=True)
        with patch("app.get_db_connection", return_value=analytics_conn):
            an_res = client.get("/analytics/heart?format=json")
        self.assertEqual(an_res.status_code, 200)
        self.assertEqual(an_res.get_json()["patient_stats"]["total_patients"], 0)
        self.assertEqual(analytics_conn.rollback_attempts, 1)
        self.assertEqual(analytics_conn.closed, 1)

    def test_ai_assistant_normalizes_postgres_datetime_timestamp(self):
        pg_dt = datetime.datetime(2026, 12, 6, 14, 32, 10, 987654)
        heart_row = db_compat.HybridRow(
            [
                "id", "patient_id", "patient_name", "age", "sex", "cp", "trestbps",
                "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope",
                "ca", "thal", "result", "probability", "risk_level", "timestamp",
            ],
            [
                1, "PID_AI_PG_1", "Ada Lovelace", 54, 0, 2, 130, 210, 0, 0, 160,
                0, 0.8, 2, 0, 3, "Absent", 22.5, "LOW", pg_dt,
            ],
        )

        class _AiFakeConn:
            def __init__(self):
                self.closed = 0

            def execute(self, sql, params=None):
                cur = MagicMock()
                cur.fetchone.return_value = heart_row
                return cur

            def close(self):
                self.closed += 1

        fake_conn = _AiFakeConn()
        fake_gemini = MagicMock()
        fake_response = MagicMock()
        fake_response.text = "Risk remains low based on recorded parameters."
        fake_gemini.models.generate_content.return_value = fake_response

        captured = {}
        orig_build_context = app_module.build_patient_clinical_context

        def _capture_context(disease_type, patient, **kwargs):
            captured["timestamp_passed"] = patient.get("timestamp")
            ctx = orig_build_context(disease_type, patient, **kwargs)
            captured["context_text"] = ctx.get("context_text", "")
            return ctx

        client = self._logged_in_client()
        with patch("app.get_db_connection", return_value=fake_conn), \
                patch("app.gemini_client", fake_gemini), \
                patch("app.build_patient_clinical_context", side_effect=_capture_context):
            resp = client.post(
                "/ai_assistant",
                json={"message": "Summarize this patient risk.", "patient_id": "PID_AI_PG_1"},
                headers={"X-CSRFToken": "test-csrf-token"},
            )

        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["reply"], "Risk remains low based on recorded parameters.")
        self.assertEqual(payload["disease_type"], "heart")
        self.assertEqual(payload["risk_level"], "LOW")
        self.assertEqual(captured["timestamp_passed"], "2026-12-06 14:32:10")
        self.assertIn("Assessment Date: 2026-12-06 14:32:10", captured["context_text"])
        self.assertNotIn("987654", captured["context_text"])
        self.assertEqual(fake_conn.closed, 1)

    def test_audit_remediation_teardown_restores_testing_config_on_failure(self):
        class _FailingChildTest(PostgresAuditRemediationTests):
            def test_force_failure(self):
                self.assertTrue(app.config.get("TESTING"))
                raise AssertionError("intentional failure to verify tearDown cleanup")

        saved_outer_testing = app.config.get("TESTING")
        temp_root_before = None
        try:
            app.config["TESTING"] = False
            case = _FailingChildTest("test_force_failure")
            result = unittest.TestResult()
            case.run(result)
            temp_root_before = case.tmp_dir.name

            self.assertEqual(len(result.failures), 1)
            self.assertFalse(app.config.get("TESTING"))
            self.assertFalse(os.path.exists(temp_root_before))
        finally:
            if saved_outer_testing is None:
                app.config.pop("TESTING", None)
            else:
                app.config["TESTING"] = saved_outer_testing


if __name__ == "__main__":
    unittest.main()
