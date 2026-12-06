"""Initial multi-disease clinical schema (users, heart, diabetes, breast cancer)

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-07 00:15:00
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    # Use if_not_exists=True so running migrations on a database initialized
    # by database.init_db() does not fail or overwrite existing schemas/data.
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("username", sa.Text(), nullable=False),
        sa.Column("password", sa.Text(), nullable=False),
        sa.UniqueConstraint("username", name="uq_users_username"),
        if_not_exists=True,
    )

    op.create_table(
        "patients",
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
        if_not_exists=True,
    )

    op.create_table(
        "diabetes_patients",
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
        if_not_exists=True,
    )

    op.create_table(
        "breast_cancer_patients",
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
        if_not_exists=True,
    )


def downgrade():
    # Warning: destructive schema rollback; run manually only in non-production or after verified backup.
    op.drop_table("breast_cancer_patients", if_exists=True)
    op.drop_table("diabetes_patients", if_exists=True)
    op.drop_table("patients", if_exists=True)
    op.drop_table("users", if_exists=True)
