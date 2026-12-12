"""SQLite database lifecycle, transaction control, migrations, and monotonic counters."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.persistence.exceptions import (
    DatabaseError,
    IntegrityViolationError,
    MigrationError,
)
from src.persistence.migrations import (
    CORE_MIGRATIONS,
    SCHEMA_MIGRATIONS_TABLE_SQL,
    Migration,
    compute_migration_checksum,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DatabaseManager:
    """Manages SQLite connections, WAL mode, foreign keys, migrations, and counters."""

    def __init__(self, db_path: Path | str, *, auto_migrate: bool = True) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._open_connections: list[sqlite3.Connection] = []
        if auto_migrate:
            self.migrate()

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with foreign keys and WAL enabled."""
        try:
            conn = sqlite3.connect(str(self.db_path), isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            self._open_connections.append(conn)
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to connect to SQLite database '{self.db_path}': {exc}") from exc

    def _release_connection(self, conn: sqlite3.Connection) -> None:
        try:
            if conn in self._open_connections:
                self._open_connections.remove(conn)
        finally:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    @contextmanager
    def transaction(
        self, conn: sqlite3.Connection | None = None, *, immediate: bool = True
    ) -> Iterator[sqlite3.Connection]:
        """Context manager providing explicit BEGIN [IMMEDIATE]/COMMIT with automatic ROLLBACK on error."""
        owns_conn = conn is None
        active = conn if conn is not None else self.connect()
        begin_sql = "BEGIN IMMEDIATE;" if immediate else "BEGIN;"
        try:
            for attempt in range(7):
                try:
                    active.execute(begin_sql)
                    break
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if attempt < 6 and ("locked" in msg or "busy" in msg):
                        time.sleep(0.01 * (2**attempt))
                        continue
                    raise
            yield active
            active.execute("COMMIT;")
        except sqlite3.IntegrityError as exc:
            try:
                if active.in_transaction:
                    active.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise IntegrityViolationError(f"Database integrity constraint violated: {exc}") from exc
        except sqlite3.Error as exc:
            try:
                if active.in_transaction:
                    active.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise DatabaseError(f"Database transaction error: {exc}") from exc
        except Exception:
            try:
                if active.in_transaction:
                    active.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            if owns_conn:
                self._release_connection(active)

    def migrate(self, migrations: Sequence[Migration] | None = None) -> int:
        """Apply pending migrations atomically and verify checksums of applied ones."""
        target_migrations = tuple(migrations if migrations is not None else CORE_MIGRATIONS)
        conn = self.connect()
        try:
            conn.execute(SCHEMA_MIGRATIONS_TABLE_SQL)
            rows = conn.execute(
                "SELECT version, name, checksum FROM schema_migrations ORDER BY version ASC"
            ).fetchall()
            applied: dict[int, tuple[str, str]] = {
                int(row["version"]): (str(row["name"]), str(row["checksum"])) for row in rows
            }

            for mig in sorted(target_migrations, key=lambda m: m.version):
                expected_checksum = compute_migration_checksum(mig.sql)
                if mig.version in applied:
                    recorded_name, recorded_checksum = applied[mig.version]
                    if recorded_checksum != expected_checksum:
                        raise MigrationError(
                            f"Checksum mismatch for applied migration v{mig.version} "
                            f"({recorded_name}): expected {expected_checksum}, found {recorded_checksum}"
                        )
                    continue

                try:
                    conn.execute("BEGIN;")
                    # executescript issues implicit COMMIT if a transaction is open, so execute statements sequentially
                    for stmt in _split_sql_statements(mig.sql):
                        conn.execute(stmt)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, applied_at, checksum) VALUES (?, ?, ?, ?)",
                        (mig.version, mig.name, utc_now_iso(), expected_checksum),
                    )
                    conn.execute("COMMIT;")
                except sqlite3.Error as exc:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise MigrationError(
                        f"Failed to apply migration v{mig.version} ({mig.name}): {exc}"
                    ) from exc

            return self.schema_version(conn=conn)
        finally:
            self._release_connection(conn)

    def schema_version(self, *, conn: sqlite3.Connection | None = None) -> int:
        """Return the highest applied migration version, or 0 if none."""
        owns_conn = conn is None
        active = conn if conn is not None else self.connect()
        try:
            row = active.execute(
                "SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations"
            ).fetchone()
            return int(row["ver"]) if row else 0
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to query schema_version: {exc}") from exc
        finally:
            if owns_conn:
                self._release_connection(active)

    def verify_integrity(self) -> dict[str, Any]:
        """Run SQLite PRAGMA integrity_check and PRAGMA foreign_key_check."""
        conn = self.connect()
        try:
            integrity_rows = [
                str(r[0]) for r in conn.execute("PRAGMA integrity_check;").fetchall()
            ]
            fk_rows = [
                dict(r) for r in conn.execute("PRAGMA foreign_key_check;").fetchall()
            ]
            ok = integrity_rows == ["ok"] and len(fk_rows) == 0
            return {
                "ok": ok,
                "integrity_check": integrity_rows,
                "foreign_key_check": fk_rows,
            }
        except sqlite3.Error as exc:
            raise DatabaseError(f"Database integrity check failed: {exc}") from exc
        finally:
            self._release_connection(conn)

    def allocate_ref(
        self,
        conn: sqlite3.Connection,
        case_id: str,
        counter_key: str,
        prefix: str,
        pad: int = 0,
    ) -> str:
        """Allocate a monotonic, never-reused identifier/ref persisted in case_counters."""
        row = conn.execute(
            "SELECT next_value FROM case_counters WHERE case_id = ? AND counter_key = ?",
            (case_id, counter_key),
        ).fetchone()
        if row is None:
            current = 1
            conn.execute(
                "INSERT INTO case_counters (case_id, counter_key, next_value) VALUES (?, ?, ?)",
                (case_id, counter_key, 2),
            )
        else:
            current = int(row["next_value"])
            conn.execute(
                "UPDATE case_counters SET next_value = ? WHERE case_id = ? AND counter_key = ?",
                (current + 1, case_id, counter_key),
            )
        num_str = f"{current:0{pad}d}" if pad > 0 else str(current)
        return f"{prefix}{num_str}"

    def close(self) -> None:
        """Close all tracked SQLite connections deterministically."""
        for conn in list(self._open_connections):
            self._release_connection(conn)


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL script into executable statements without using executescript()."""
    statements: list[str] = []
    buf: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buf.append(line)
        if sqlite3.complete_statement("\n".join(buf)):
            stmt = "\n".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf.clear()
    trailing = "\n".join(buf).strip()
    if trailing:
        statements.append(trailing)
    return statements
