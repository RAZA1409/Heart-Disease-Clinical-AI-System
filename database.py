import os
import sqlite3
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash

from db_compat import (
    get_configured_database_url,
    get_integrity_error_types,
    get_postgres_connection,
    is_postgres_configured,
)

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_database_path():
    return os.getenv("DATABASE_PATH", os.path.join(BASE_DIR, "database.db"))


def get_database_url():
    return get_configured_database_url()


def is_postgres_enabled():
    return is_postgres_configured()


def get_db_backend():
    return "postgresql" if is_postgres_enabled() else "sqlite"


DATABASE_PATH = get_database_path()

SQLITE_SCHEMA_STATEMENTS = (
    """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )
    """,
    """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            sex INTEGER,
            cp INTEGER,
            trestbps INTEGER,
            chol INTEGER,
            fbs INTEGER,
            restecg INTEGER,
            thalach INTEGER,
            exang INTEGER,
            oldpeak REAL,
            slope INTEGER,
            ca INTEGER,
            thal INTEGER,
            result TEXT,
            probability REAL,
            risk_level TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """,
    """
        CREATE TABLE IF NOT EXISTS diabetes_patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            pregnancies INTEGER,
            glucose REAL,
            blood_pressure REAL,
            skin_thickness REAL,
            insulin REAL,
            bmi REAL,
            dpf REAL,
            result TEXT,
            probability REAL,
            risk_level TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """,
    """
        CREATE TABLE IF NOT EXISTS breast_cancer_patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            mean_radius REAL,
            mean_texture REAL,
            mean_perimeter REAL,
            mean_area REAL,
            mean_smoothness REAL,
            mean_compactness REAL,
            mean_concavity REAL,
            mean_concave_points REAL,
            mean_symmetry REAL,
            mean_fractal_dimension REAL,
            radius_error REAL,
            texture_error REAL,
            perimeter_error REAL,
            area_error REAL,
            smoothness_error REAL,
            compactness_error REAL,
            concavity_error REAL,
            concave_points_error REAL,
            symmetry_error REAL,
            fractal_dimension_error REAL,
            worst_radius REAL,
            worst_texture REAL,
            worst_perimeter REAL,
            worst_area REAL,
            worst_smoothness REAL,
            worst_compactness REAL,
            worst_concavity REAL,
            worst_concave_points REAL,
            worst_symmetry REAL,
            worst_fractal_dimension REAL,
            result TEXT,
            probability REAL,
            risk_level TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """,
)

POSTGRES_SCHEMA_STATEMENTS = (
    """
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            username TEXT NOT NULL,
            password TEXT NOT NULL,
            CONSTRAINT uq_users_username UNIQUE (username)
        )
    """,
    """
        CREATE TABLE IF NOT EXISTS patients (
            id SERIAL PRIMARY KEY,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            sex INTEGER,
            cp INTEGER,
            trestbps INTEGER,
            chol INTEGER,
            fbs INTEGER,
            restecg INTEGER,
            thalach INTEGER,
            exang INTEGER,
            oldpeak DOUBLE PRECISION,
            slope INTEGER,
            ca INTEGER,
            thal INTEGER,
            result TEXT,
            probability DOUBLE PRECISION,
            risk_level TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """,
    """
        CREATE TABLE IF NOT EXISTS diabetes_patients (
            id SERIAL PRIMARY KEY,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            pregnancies INTEGER,
            glucose DOUBLE PRECISION,
            blood_pressure DOUBLE PRECISION,
            skin_thickness DOUBLE PRECISION,
            insulin DOUBLE PRECISION,
            bmi DOUBLE PRECISION,
            dpf DOUBLE PRECISION,
            result TEXT,
            probability DOUBLE PRECISION,
            risk_level TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """,
    """
        CREATE TABLE IF NOT EXISTS breast_cancer_patients (
            id SERIAL PRIMARY KEY,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            mean_radius DOUBLE PRECISION,
            mean_texture DOUBLE PRECISION,
            mean_perimeter DOUBLE PRECISION,
            mean_area DOUBLE PRECISION,
            mean_smoothness DOUBLE PRECISION,
            mean_compactness DOUBLE PRECISION,
            mean_concavity DOUBLE PRECISION,
            mean_concave_points DOUBLE PRECISION,
            mean_symmetry DOUBLE PRECISION,
            mean_fractal_dimension DOUBLE PRECISION,
            radius_error DOUBLE PRECISION,
            texture_error DOUBLE PRECISION,
            perimeter_error DOUBLE PRECISION,
            area_error DOUBLE PRECISION,
            smoothness_error DOUBLE PRECISION,
            compactness_error DOUBLE PRECISION,
            concavity_error DOUBLE PRECISION,
            concave_points_error DOUBLE PRECISION,
            symmetry_error DOUBLE PRECISION,
            fractal_dimension_error DOUBLE PRECISION,
            worst_radius DOUBLE PRECISION,
            worst_texture DOUBLE PRECISION,
            worst_perimeter DOUBLE PRECISION,
            worst_area DOUBLE PRECISION,
            worst_smoothness DOUBLE PRECISION,
            worst_compactness DOUBLE PRECISION,
            worst_concavity DOUBLE PRECISION,
            worst_concave_points DOUBLE PRECISION,
            worst_symmetry DOUBLE PRECISION,
            worst_fractal_dimension DOUBLE PRECISION,
            result TEXT,
            probability DOUBLE PRECISION,
            risk_level TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """,
)


def get_db_connection():
    db_url = get_database_url()
    if db_url:
        # PostgreSQL mode via Psycopg 3 compatibility adapter; never falls back to SQLite.
        return get_postgres_connection(db_url)

    db_path = get_database_path()
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


POSTGRES_INIT_DB_LOCK_ID = 84261937


def init_db():
    conn = get_db_connection()
    is_pg = getattr(conn, "backend", None) == "postgresql"
    schema_statements = POSTGRES_SCHEMA_STATEMENTS if is_pg else SQLITE_SCHEMA_STATEMENTS
    integrity_errors = get_integrity_error_types()
    cursor = None
    lock_acquired = False

    try:
        cursor = conn.cursor()

        if is_pg:
            cursor.execute("SELECT pg_advisory_lock(?)", (POSTGRES_INIT_DB_LOCK_ID,))
            lock_acquired = True

        for ddl in schema_statements:
            cursor.execute(ddl)

        # Ensure schema tables are committed even if subsequent production admin validation raises.
        conn.commit()

        # Admin account management
        cursor.execute(
            "SELECT id FROM users WHERE username = ?",
            ("admin",)
        )
        existing_admin = cursor.fetchone()

        is_production = os.getenv("RENDER") is not None or os.getenv("FLASK_ENV") == "production"
        default_admin_pass = os.getenv("ADMIN_DEFAULT_PASSWORD")
        sync_on_startup = os.getenv("ADMIN_SYNC_ON_STARTUP", "false").lower() in ("true", "1")

        if not existing_admin:
            if not default_admin_pass:
                if is_production:
                    raise RuntimeError(
                        "FATAL: ADMIN_DEFAULT_PASSWORD environment variable is not configured. "
                        "In production, a secure ADMIN_DEFAULT_PASSWORD is required to initialize the administrator account."
                    )
                default_admin_pass = "admin123"

            hashed_password = generate_password_hash(default_admin_pass)
            if is_pg:
                try:
                    cursor.execute(
                        "INSERT INTO users (username, password) VALUES (?, ?) ON CONFLICT (username) DO NOTHING",
                        ("admin", hashed_password)
                    )
                except integrity_errors:
                    conn.rollback()
            else:
                try:
                    cursor.execute(
                        "INSERT INTO users (username, password) VALUES (?, ?)",
                        ("admin", hashed_password)
                    )
                except integrity_errors:
                    pass
        elif sync_on_startup:
            if not default_admin_pass:
                if is_production:
                    raise RuntimeError(
                        "FATAL: ADMIN_DEFAULT_PASSWORD environment variable is not configured. "
                        "In production, a secure ADMIN_DEFAULT_PASSWORD is required to synchronize the administrator account."
                    )
                default_admin_pass = "admin123"

            hashed_password = generate_password_hash(default_admin_pass)
            cursor.execute(
                "UPDATE users SET password = ? WHERE username = ?",
                (hashed_password, "admin")
            )

        conn.commit()
    finally:
        if is_pg and lock_acquired:
            try:
                conn.rollback()
            except Exception:
                pass
            try:
                if cursor is None:
                    cursor = conn.cursor()
                cursor.execute("SELECT pg_advisory_unlock(?)", (POSTGRES_INIT_DB_LOCK_ID,))
                conn.commit()
            except Exception:
                pass
        conn.close()
