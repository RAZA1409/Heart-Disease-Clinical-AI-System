from logging.config import fileConfig
import os
import sys

from alembic import context
from dotenv import load_dotenv
import sqlalchemy as sa
from sqlalchemy import engine_from_config, pool

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

load_dotenv()

from database import get_database_path  # noqa: E402
from db_compat import get_configured_database_url, to_sqlalchemy_postgres_url  # noqa: E402

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Canonical SQLAlchemy MetaData representing the four existing application tables.
target_metadata = sa.MetaData()

sa.Table(
    "users",
    target_metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("username", sa.Text(), nullable=False),
    sa.Column("password", sa.Text(), nullable=False),
    sa.UniqueConstraint("username", name="uq_users_username"),
)

sa.Table(
    "patients",
    target_metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("patient_id", sa.Text(), nullable=True),
    sa.Column("patient_name", sa.Text(), nullable=True),
    sa.Column("age", sa.Integer(), nullable=True),
    sa.Column("sex", sa.Integer(), nullable=True),
    sa.Column("cp", sa.Integer(), nullable=True),
    sa.Column("trestbps", sa.Integer(), nullable=True),
    sa.Column("chol", sa.Integer(), nullable=True),
    sa.Column("fbs", sa.Integer(), nullable=True),
    sa.Column("restecg", sa.Integer(), nullable=True),
    sa.Column("thalach", sa.Integer(), nullable=True),
    sa.Column("exang", sa.Integer(), nullable=True),
    sa.Column("oldpeak", sa.Double(), nullable=True),
    sa.Column("slope", sa.Integer(), nullable=True),
    sa.Column("ca", sa.Integer(), nullable=True),
    sa.Column("thal", sa.Integer(), nullable=True),
    sa.Column("result", sa.Text(), nullable=True),
    sa.Column("probability", sa.Double(), nullable=True),
    sa.Column("risk_level", sa.Text(), nullable=True),
    sa.Column("timestamp", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
)

sa.Table(
    "diabetes_patients",
    target_metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("patient_id", sa.Text(), nullable=True),
    sa.Column("patient_name", sa.Text(), nullable=True),
    sa.Column("age", sa.Integer(), nullable=True),
    sa.Column("pregnancies", sa.Integer(), nullable=True),
    sa.Column("glucose", sa.Double(), nullable=True),
    sa.Column("blood_pressure", sa.Double(), nullable=True),
    sa.Column("skin_thickness", sa.Double(), nullable=True),
    sa.Column("insulin", sa.Double(), nullable=True),
    sa.Column("bmi", sa.Double(), nullable=True),
    sa.Column("dpf", sa.Double(), nullable=True),
    sa.Column("result", sa.Text(), nullable=True),
    sa.Column("probability", sa.Double(), nullable=True),
    sa.Column("risk_level", sa.Text(), nullable=True),
    sa.Column("timestamp", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
)

sa.Table(
    "breast_cancer_patients",
    target_metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("patient_id", sa.Text(), nullable=True),
    sa.Column("patient_name", sa.Text(), nullable=True),
    sa.Column("age", sa.Integer(), nullable=True),
    sa.Column("mean_radius", sa.Double(), nullable=True),
    sa.Column("mean_texture", sa.Double(), nullable=True),
    sa.Column("mean_perimeter", sa.Double(), nullable=True),
    sa.Column("mean_area", sa.Double(), nullable=True),
    sa.Column("mean_smoothness", sa.Double(), nullable=True),
    sa.Column("mean_compactness", sa.Double(), nullable=True),
    sa.Column("mean_concavity", sa.Double(), nullable=True),
    sa.Column("mean_concave_points", sa.Double(), nullable=True),
    sa.Column("mean_symmetry", sa.Double(), nullable=True),
    sa.Column("mean_fractal_dimension", sa.Double(), nullable=True),
    sa.Column("radius_error", sa.Double(), nullable=True),
    sa.Column("texture_error", sa.Double(), nullable=True),
    sa.Column("perimeter_error", sa.Double(), nullable=True),
    sa.Column("area_error", sa.Double(), nullable=True),
    sa.Column("smoothness_error", sa.Double(), nullable=True),
    sa.Column("compactness_error", sa.Double(), nullable=True),
    sa.Column("concavity_error", sa.Double(), nullable=True),
    sa.Column("concave_points_error", sa.Double(), nullable=True),
    sa.Column("symmetry_error", sa.Double(), nullable=True),
    sa.Column("fractal_dimension_error", sa.Double(), nullable=True),
    sa.Column("worst_radius", sa.Double(), nullable=True),
    sa.Column("worst_texture", sa.Double(), nullable=True),
    sa.Column("worst_perimeter", sa.Double(), nullable=True),
    sa.Column("worst_area", sa.Double(), nullable=True),
    sa.Column("worst_smoothness", sa.Double(), nullable=True),
    sa.Column("worst_compactness", sa.Double(), nullable=True),
    sa.Column("worst_concavity", sa.Double(), nullable=True),
    sa.Column("worst_concave_points", sa.Double(), nullable=True),
    sa.Column("worst_symmetry", sa.Double(), nullable=True),
    sa.Column("worst_fractal_dimension", sa.Double(), nullable=True),
    sa.Column("result", sa.Text(), nullable=True),
    sa.Column("probability", sa.Double(), nullable=True),
    sa.Column("risk_level", sa.Text(), nullable=True),
    sa.Column("timestamp", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
)


def get_alembic_database_url():
    """
    Resolve runtime migration database URL.
    - Uses DATABASE_URL (normalized to postgresql+psycopg://) when configured.
    - Otherwise falls back to configured local SQLite DATABASE_PATH.
    - Explicit alembic.ini `-x sqlalchemy.url=...` override takes precedence if set.
    """
    pg_url = get_configured_database_url()
    if pg_url:
        return to_sqlalchemy_postgres_url(pg_url)

    ini_url = (config.get_main_option("sqlalchemy.url") or "").strip()
    if ini_url:
        return ini_url

    sqlite_path = os.path.abspath(get_database_path()).replace("\\", "/")
    return f"sqlite:///{sqlite_path}"


def run_migrations_offline():
    url = get_alembic_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    section = config.get_section(config.config_ini_section) or {}
    section["sqlalchemy.url"] = get_alembic_database_url()

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
