# PostgreSQL Migration Guide

This guide documents the dual-database architecture (SQLite + PostgreSQL) added for the Multi-Disease Clinical AI System, along with safe setup, migration, verification, and rollback procedures.

> [!IMPORTANT]
> **Production Safety Rule:** Never test migrations or experimental scripts against the production Render database or delete existing SQLite backups (`database.db`, `database.db.bak`, `docs/archive/heart_disease.db.bak`). Always use a **separate staging/test PostgreSQL instance** first.

---

## 1. How Dual-Database Selection Works

Database selection happens dynamically in `database.py` and `db_compat.py` using environment variables:

1. **PostgreSQL mode (`DATABASE_URL` is set and non-empty):**
   - Connects exclusively through Psycopg 3 (`db_compat.get_postgres_connection()`).
   - Accepts standard `postgresql://...`, Render-style `postgres://...`, and `postgresql+psycopg://...` URLs.
   - Translates SQLite `?` placeholders safely to Psycopg `%s` via lexical scanning (ignoring `?` inside string literals, quoted identifiers, comments, nested block comments, and PostgreSQL dollar-quoted blocks) and wraps returned rows in `HybridRow` (`row[0]`, `row["column"]`, `dict(row)`).
   - **Fail-fast safety:** If `DATABASE_URL` is invalid or PostgreSQL is unreachable, connection or initialization fails explicitly and **never falls back silently to SQLite**.

2. **SQLite mode (`DATABASE_URL` is unset or blank — default):**
   - Uses `DATABASE_PATH` (defaults to `database.db` in the project root).
   - Returns a native `sqlite3.Connection` with `sqlite3.Row`, preserving all local development workflows and automated tests untouched.

---

## 2. Local SQLite Environment

Keep `DATABASE_URL` unset (or commented out) in `.env`:

```env
DATABASE_PATH=database.db
SECRET_KEY=your_local_dev_secret
ADMIN_DEFAULT_PASSWORD=your_local_admin_password
```

Initialize local SQLite tables (optional; also runs automatically via `init_db()`):

```powershell
.\venv\Scripts\python.exe init_db.py
```

---

## 3. Separate Test PostgreSQL Database Setup

Create an isolated local or container test PostgreSQL database (never use a production connection string):

```sql
CREATE USER clinical_test WITH PASSWORD 'replace_with_test_password';
CREATE DATABASE clinical_ai_test OWNER clinical_test;
```

In your shell session (PowerShell):

```powershell
$env:DATABASE_URL = "postgresql://clinical_test:replace_with_test_password@localhost:5432/clinical_ai_test"
$env:ADMIN_DEFAULT_PASSWORD = "TempTestAdminPassword123!"
$env:FLASK_ENV = "development"
```

---

## 4. Initializing the PostgreSQL Schema

Option A — **Application initializer** (`SERIAL PRIMARY KEY`, `DOUBLE PRECISION`, `TIMESTAMP DEFAULT CURRENT_TIMESTAMP`, plus idempotent admin user seed):

```powershell
.\venv\Scripts\python.exe init_db.py
```

Option B — **Alembic migration**:

1. Inspect the SQL offline before executing:
   ```powershell
   .\venv\Scripts\alembic.exe upgrade head --sql
   ```
2. Apply initial schema (`0001_initial_schema`) to the **separate test PostgreSQL database**:
   ```powershell
   .\venv\Scripts\alembic.exe upgrade head
   ```
3. Note: `0001_initial_schema` uses `if_not_exists=True` on all four tables (`users`, `patients`, `diabetes_patients`, `breast_cancer_patients`), so running it after `init_db()` will not overwrite existing schemas or fail on existing tables. When running `init_db()` after an Alembic-only schema creation, `init_db()` will safely seed the `admin` user if absent.

Check migration revision status at any time:

```powershell
.\venv\Scripts\alembic.exe current
```

---

## 5. Verifying Database Connectivity

Run a read-only sanity check against your active `DATABASE_URL` (or local SQLite when `DATABASE_URL` is unset):

```powershell
.\venv\Scripts\python.exe -c "from database import get_db_backend, get_db_connection; conn = get_db_connection(); row = conn.execute('SELECT COUNT(*) AS user_count FROM users').fetchone(); print('Backend:', get_db_backend(), 'Users:', row['user_count'], dict(row)); conn.close()"
```

---

## 6. Migrating Existing SQLite Data to PostgreSQL Safely

1. **Back up both databases first:**
   - Copy `database.db` to a read-only timestamped backup (`Copy-Item database.db database.db.pre_pg_backup`).
   - Snapshot target PostgreSQL DB with `pg_dump` before writing.
2. **Initialize empty PostgreSQL tables** on the target DB via `init_db()` or `alembic upgrade head`.
3. **Copy records read-only from SQLite to PostgreSQL** preserving primary keys (`id`), `patient_id`, `patient_name`, numeric measurements, predictions, `risk_level`, `timestamp`, and password hashes (`users.password`):
   - Tables to copy in order: `users`, `patients`, `diabetes_patients`, `breast_cancer_patients`.
   - For `users`, match/conflict on `username` (`ON CONFLICT (username) DO NOTHING` or merge carefully so existing hashed passwords are preserved).
4. **Reset PostgreSQL `SERIAL` sequences** immediately after loading rows with explicit `id` values so future `INSERT` calls do not collide with copied IDs:
   ```sql
   SELECT setval(pg_get_serial_sequence('users', 'id'), COALESCE((SELECT MAX(id) FROM users), 1));
   SELECT setval(pg_get_serial_sequence('patients', 'id'), COALESCE((SELECT MAX(id) FROM patients), 1));
   SELECT setval(pg_get_serial_sequence('diabetes_patients', 'id'), COALESCE((SELECT MAX(id) FROM diabetes_patients), 1));
   SELECT setval(pg_get_serial_sequence('breast_cancer_patients', 'id'), COALESCE((SELECT MAX(id) FROM breast_cancer_patients), 1));
   ```
5. **Verify parity:** Compare row counts, latest timestamps, and sample records (all 3 clinical modules + admin login hash check) between SQLite and PostgreSQL.

---

## 7. Future Render Configuration (When Ready to Cut Over)

Do **not** modify the running production Render service until staging/test verification is complete and SQLite data migration has been verified. When ready:

1. Provision a Managed PostgreSQL database in Render and copy its **Internal Database URL**.
2. Create a backup export of the existing production SQLite `/var/data/database.db` file and migrate historical rows to PostgreSQL + reset sequences.
3. In the Render Web Service Environment tab:
   - Set `DATABASE_URL` to the Managed PostgreSQL connection URL.
   - Ensure `SECRET_KEY`, `ADMIN_DEFAULT_PASSWORD`, `ADMIN_RECOVERY_CODE`, and `ADMIN_SYNC_ON_STARTUP=false` are configured.
   - Keep `Procfile` startup command (`python -c "from database import init_db; init_db()" && gunicorn --workers 2 app:app`) or run `alembic upgrade head` in the pre-deploy step.
4. Verify `/login`, `/dashboard`, `/history`, `/diabetes/history`, `/breast_cancer/history`, all 3 prediction endpoints, PDF reports, and AI Assistant on Render before retiring the SQLite disk copy.

---

## 8. Backup & Rollback Precautions

- **Before any schema or data migration:** Take a file backup of `database.db` and run `pg_dump -Fc -f backup.dump "$DATABASE_URL"` on PostgreSQL.
- **Keep old SQLite disk intact during initial PostgreSQL rollout:** Retain the Render Persistent Disk `/var/data/database.db` read-only backup for at least 7–14 days after cutover.
- **Fast rollback:** Unsetting `DATABASE_URL` (with `DATABASE_PATH` still pointing to the intact SQLite file) immediately restores SQLite mode on restart, though any assessments written only to PostgreSQL after cutover would need to be exported first if rolling back permanently.
- **Never run `alembic downgrade`** against a production database without a verified backup, as `0001_initial_schema` `downgrade()` drops all four clinical tables.
