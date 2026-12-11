"""
Sequential SQLite database migration runner.
Tracks applied versions in `schema_migrations` and executes each migration
inside an explicit transaction without using `executescript()`.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Iterator, List, Tuple


DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


@contextmanager
def _migration_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a short-lived SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
    finally:
        conn.close()


def _split_sql_statements(sql_text: str) -> List[str]:
    """
    Split SQL file content into individual executable statements using
    sqlite3.complete_statement() so explicit transactions are preserved.
    """
    statements: List[str] = []
    buffer: List[str] = []
    for line in sql_text.splitlines(keepends=True):
        stripped = line.strip()
        if not buffer and (not stripped or stripped.startswith("--")):
            continue
        buffer.append(line)
        candidate = "".join(buffer)
        if sqlite3.complete_statement(candidate):
            cleaned = candidate.strip()
            if cleaned:
                statements.append(cleaned)
            buffer.clear()

    leftover = "".join(buffer).strip()
    if leftover:
        statements.append(leftover)
    return statements


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE;")
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def run_migrations(
    db_path: Path,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
) -> List[Tuple[str, str]]:
    """
    Apply all pending numbered `.sql` migrations sequentially.
    Returns a list of `(version, filename)` tuples applied in this call.
    """
    if not migrations_dir.exists():
        raise FileNotFoundError(f"Migrations directory not found: {migrations_dir}")

    migration_files = sorted(
        migrations_dir.glob("*.sql"),
        key=lambda p: p.name,
    )

    applied_now: List[Tuple[str, str]] = []

    with _migration_connection(db_path) as conn:
        _ensure_migrations_table(conn)
        rows = conn.execute("SELECT version FROM schema_migrations;").fetchall()
        applied_versions = {row["version"] for row in rows}

        for sql_file in migration_files:
            version = sql_file.name.split("_", 1)[0]
            if version in applied_versions:
                continue

            sql_text = sql_file.read_text(encoding="utf-8")
            statements = _split_sql_statements(sql_text)

            conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in statements:
                    conn.execute(stmt)

                now_iso = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO schema_migrations (version, filename, applied_at) VALUES (?, ?, ?);",
                    (version, sql_file.name, now_iso),
                )
                conn.commit()
                applied_versions.add(version)
                applied_now.append((version, sql_file.name))
            except Exception:
                conn.rollback()
                raise

    return applied_now

