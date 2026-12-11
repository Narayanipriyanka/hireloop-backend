"""
SQLite Persistence Service for AI Recruitment Operations.
Uses one short-lived connection per operation/transaction with
PRAGMA foreign_keys = ON, explicit commit/rollback, and guaranteed closure.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, TYPE_CHECKING
import uuid

from config.settings import settings
from schemas.candidate_schema import CandidateProfile
from schemas.evaluation_schema import CandidateEvaluationReport
from schemas.job_schema import JobDescription
from services.db_migrations import DEFAULT_MIGRATIONS_DIR, run_migrations

if TYPE_CHECKING:
    from services.screening_service import ScreeningServiceResult


class DatabaseService:
    """
    Transactional SQLite persistence layer for jobs, candidates,
    screening runs, evaluations, and audit logs.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
    ):
        self.db_path = Path(db_path) if db_path is not None else settings.sqlite_db_path
        self.migrations_dir = migrations_dir
        self._initialized = False

    def initialize(self) -> List[tuple]:
        """Run pending SQLite migrations and mark service initialized."""
        applied = run_migrations(self.db_path, migrations_dir=self.migrations_dir)
        self._initialized = True
        return applied

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Public context manager for a short-lived SQLite connection with foreign keys enabled."""
        if not self._initialized:
            self.initialize()

        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def _get_connection(self) -> Iterator[sqlite3.Connection]:
        """Backward-compatible alias for connection()."""
        with self.connection() as conn:
            yield conn

    @staticmethod
    def compute_sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_payload_fingerprint(jd_hash: str, content_hashes: List[str]) -> str:
        canonical = f"{jd_hash}|{','.join(sorted(content_hashes))}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save_screening_bundle(
        self,
        operation_id: str,
        jd_raw_text: str,
        job_desc: Optional[JobDescription],
        candidate_records: List[Dict[str, Any]],
        reports: List[CandidateEvaluationReport],
        total_resumes_processed: int,
        duplicates_skipped: int,
        execution_duration_seconds: float,
        errors: Dict[str, List[str]],
        execution_logs: List[str],
    ) -> str:
        """
        Atomically persist job, candidates, screening run, evaluations, and audit log.
        Enforces idempotency via `operation_id` and `payload_fingerprint`.
        Returns the persisted `run_id`.
        """
        if not operation_id or not operation_id.strip():
            raise ValueError("operation_id must be a non-empty string.")

        now_iso = datetime.now(timezone.utc).isoformat()
        jd_hash = self.compute_sha256(jd_raw_text.strip())
        content_hashes = [str(c.get("content_hash", "")) for c in candidate_records]
        payload_fingerprint = self.compute_payload_fingerprint(jd_hash, content_hashes)

        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")

            existing = conn.execute(
                "SELECT run_id, payload_fingerprint FROM screening_runs WHERE idempotency_key = ?;",
                (operation_id,),
            ).fetchone()

            if existing is not None:
                if existing["payload_fingerprint"] != payload_fingerprint:
                    raise ValueError(
                        f"Idempotency conflict: operation_id '{operation_id}' already exists "
                        "with a different job/candidate payload."
                    )
                return str(existing["run_id"])

            job_id = str(uuid.uuid4())
            effective_jd = job_desc or JobDescription(job_title="Unspecified Role")
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, jd_hash, job_title, department, experience_level,
                    raw_text, structured_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    job_id,
                    jd_hash,
                    effective_jd.job_title,
                    effective_jd.department,
                    effective_jd.experience_level,
                    jd_raw_text,
                    effective_jd.model_dump_json(),
                    now_iso,
                ),
            )

            # Map candidate_id -> persisted candidate_id (preserving existing IDs for identical content_hash)
            persisted_candidate_ids: Dict[str, str] = {}
            for rec in candidate_records:
                cid = str(rec["candidate_id"])
                c_hash = str(rec["content_hash"])
                source_fn = str(rec.get("source_filename", "unknown_resume.pdf"))
                profile: CandidateProfile = rec.get("profile") or CandidateProfile()

                existing_cand = conn.execute(
                    "SELECT candidate_id FROM candidates WHERE content_hash = ?;",
                    (c_hash,),
                ).fetchone()

                if existing_cand is not None:
                    persisted_cid = str(existing_cand["candidate_id"])
                    persisted_candidate_ids[cid] = persisted_cid
                    continue

                # Ensure we never overwrite an existing candidate_id with different content
                id_collision = conn.execute(
                    "SELECT candidate_id FROM candidates WHERE candidate_id = ?;",
                    (cid,),
                ).fetchone()
                persisted_cid = cid if id_collision is None else f"{cid}_{c_hash[:8]}"
                persisted_candidate_ids[cid] = persisted_cid

                conn.execute(
                    """
                    INSERT INTO candidates (
                        candidate_id, content_hash, source_filename,
                        full_name, email, phone, location, profile_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        persisted_cid,
                        c_hash,
                        source_fn,
                        profile.contact_info.full_name or None,
                        profile.contact_info.email,
                        profile.contact_info.phone,
                        profile.contact_info.location,
                        profile.model_dump_json(),
                        now_iso,
                        now_iso,
                    ),
                )

            run_id = str(uuid.uuid4())
            status = "COMPLETED" if not errors else ("PARTIAL" if reports else "FAILED")
            conn.execute(
                """
                INSERT INTO screening_runs (
                    run_id, idempotency_key, payload_fingerprint, job_id,
                    total_resumes_processed, duplicates_skipped,
                    execution_duration_seconds, errors_json, execution_logs_json,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    operation_id,
                    payload_fingerprint,
                    job_id,
                    total_resumes_processed,
                    duplicates_skipped,
                    execution_duration_seconds,
                    json.dumps(errors),
                    json.dumps(execution_logs),
                    status,
                    now_iso,
                ),
            )

            for report in reports:
                raw_cid = str(report.candidate_id or "")
                target_cid = persisted_candidate_ids.get(raw_cid, raw_cid)
                conn.execute(
                    """
                    INSERT INTO evaluations (
                        evaluation_id, run_id, job_id, candidate_id,
                        mandatory_score, optional_score, overall_match_score,
                        report_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(uuid.uuid4()),
                        run_id,
                        job_id,
                        target_cid,
                        float(report.scores.mandatory_score),
                        float(report.scores.optional_score),
                        float(report.scores.overall_match_score),
                        report.model_dump_json(),
                        now_iso,
                    ),
                )

            conn.execute(
                """
                INSERT INTO audit_logs (event_type, entity_id, details_json, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (
                    "SCREENING_RUN_SAVED",
                    run_id,
                    json.dumps({"job_id": job_id, "evaluations_count": len(reports)}),
                    now_iso,
                ),
            )

            return run_id

    def list_screening_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent screening runs joined with job title."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT r.run_id, r.idempotency_key, r.job_id, j.job_title,
                       r.total_resumes_processed, r.duplicates_skipped,
                       r.execution_duration_seconds, r.status, r.created_at
                FROM screening_runs r
                JOIN jobs j ON r.job_id = j.job_id
                ORDER BY r.created_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def load_screening_result(self, run_id: str) -> Optional["ScreeningServiceResult"]:
        """Reconstruct a ScreeningServiceResult from SQLite for UI restoration."""
        from services.screening_service import ScreeningServiceResult

        with self._get_connection() as conn:
            run_row = conn.execute(
                "SELECT * FROM screening_runs WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
            if run_row is None:
                return None

            eval_rows = conn.execute(
                "SELECT report_json FROM evaluations WHERE run_id = ? ORDER BY overall_match_score DESC;",
                (run_id,),
            ).fetchall()

            reports = [
                CandidateEvaluationReport.model_validate_json(row["report_json"]).model_dump()
                for row in eval_rows
            ]

            return ScreeningServiceResult(
                reports=reports,
                total_resumes_processed=int(run_row["total_resumes_processed"]),
                duplicates_skipped=int(run_row["duplicates_skipped"]),
                errors=json.loads(run_row["errors_json"]),
                execution_logs=json.loads(run_row["execution_logs_json"]),
                execution_duration_seconds=float(run_row["execution_duration_seconds"]),
                run_id=str(run_row["run_id"]),
                operation_id=str(run_row["idempotency_key"]),
            )

    def get_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?;",
                (candidate_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def _ensure_pending_approvals_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_approvals (
                operation_id TEXT PRIMARY KEY,
                user_email TEXT NOT NULL,
                user_question TEXT NOT NULL,
                task_results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    def save_pending_approval(
        self,
        operation_id: str,
        user_email: str,
        user_question: str,
        task_results: Dict[str, Any],
    ) -> None:
        serialized = {}
        for k, v in (task_results or {}).items():
            serialized[k] = v.model_dump() if hasattr(v, "model_dump") else v
        with self.connection() as conn:
            self._ensure_pending_approvals_table(conn)
            conn.execute(
                """
                INSERT OR REPLACE INTO pending_approvals
                    (operation_id, user_email, user_question, task_results_json, created_at)
                VALUES (?, ?, ?, ?, datetime('now'));
                """,
                (operation_id, user_email, user_question, json.dumps(serialized, default=str)),
            )

    def pop_pending_approval(self, user_email: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            self._ensure_pending_approvals_table(conn)
            row = conn.execute(
                """
                SELECT operation_id, user_email, user_question, task_results_json
                FROM pending_approvals
                WHERE user_email = ?
                ORDER BY created_at DESC LIMIT 1;
                """,
                (user_email,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT operation_id, user_email, user_question, task_results_json
                    FROM pending_approvals
                    ORDER BY created_at DESC LIMIT 1;
                    """
                ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM pending_approvals WHERE operation_id = ?;", (row["operation_id"],))
            return {
                "operation_id": row["operation_id"],
                "user_email": row["user_email"],
                "user_question": row["user_question"],
                "task_results": json.loads(row["task_results_json"]),
            }

    def filter_candidates(
        self,
        skills: Optional[List[str]] = None,
        min_experience: Optional[float] = None,
        location: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Deterministic SQL pre-filter for hybrid search."""
        with self.connection() as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(candidates);").fetchall()}
            clauses: List[str] = []
            params: List[Any] = []
            if min_experience is not None and "years_of_experience" in cols:
                clauses.append("COALESCE(years_of_experience, 0) >= ?")
                params.append(float(min_experience))
            if location and "current_location" in cols:
                clauses.append("LOWER(COALESCE(current_location, '')) LIKE ?")
                params.append(f"%{location.lower()}%")
            if skills and "skills" in cols:
                for sk in skills:
                    clauses.append("LOWER(COALESCE(skills, '')) LIKE ?")
                    params.append(f"%{sk.lower()}%")
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(f"SELECT * FROM candidates {where_sql};", tuple(params)).fetchall()
            return [dict(r) for r in rows]

    def _ensure_pipeline_stage_column(self, conn: sqlite3.Connection) -> None:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(candidates);").fetchall()}
        if "pipeline_stage" not in cols:
            conn.execute("ALTER TABLE candidates ADD COLUMN pipeline_stage TEXT DEFAULT 'New';")

    def list_pipeline_candidates(self) -> List[Dict[str, Any]]:
        """Return candidates with their pipeline_stage and latest evaluation scorecard."""
        with self.connection() as conn:
            self._ensure_pipeline_stage_column(conn)
            rows = conn.execute(
                """
                SELECT c.*, e.overall_match_score, e.report_json
                FROM candidates c
                LEFT JOIN evaluations e ON e.evaluation_id = (
                    SELECT e2.evaluation_id FROM evaluations e2
                    WHERE e2.candidate_id = c.candidate_id
                    ORDER BY e2.created_at DESC LIMIT 1
                )
                ORDER BY COALESCE(e.overall_match_score, 0) DESC, c.created_at DESC;
                """
            ).fetchall()
            result: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                if not item.get("pipeline_stage"):
                    item["pipeline_stage"] = "New"
                if item.get("report_json"):
                    try:
                        item["scorecard"] = json.loads(item["report_json"])
                    except Exception:
                        item["scorecard"] = None
                else:
                    item["scorecard"] = None
                item.pop("report_json", None)
                result.append(item)
            return result

    def update_candidate_stage(self, candidate_id: str, stage: str) -> bool:
        with self.connection() as conn:
            self._ensure_pipeline_stage_column(conn)
            cur = conn.execute(
                "UPDATE candidates SET pipeline_stage = ? WHERE candidate_id = ?;",
                (stage, candidate_id),
            )
            return cur.rowcount > 0

    def _ensure_panelists_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS panelists (
                panelist_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                role TEXT NOT NULL,
                email TEXT,
                availability_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        count = conn.execute("SELECT COUNT(*) FROM panelists;").fetchone()[0]
        if count == 0:
            defaults = [
                ("pan_1", "Dr. Meera Kapoor", "Engineering Director", "meera.kapoor@company.com", json.dumps(["0010100", "1010000", "0110010"])),
                ("pan_2", "Arjun Patel", "Staff Engineer", "arjun.patel@company.com", json.dumps(["1001010", "0101100", "0001001"])),
                ("pan_3", "Nisha Rao", "Engineering Manager", "nisha.rao@company.com", json.dumps(["0100001", "0000110", "1010100"])),
                ("pan_4", "Imran Sheikh", "Principal Architect", "imran.sheikh@company.com", json.dumps(["0011000", "1100001", "0100010"])),
                ("pan_5", "Divya Menon", "HR Partner", "divya.menon@company.com", json.dumps(["1000100", "0010010", "0000101"])),
            ]
            conn.executemany(
                """
                INSERT INTO panelists (panelist_id, name, role, email, availability_json, created_at)
                VALUES (?, ?, ?, ?, ?, datetime('now'));
                """,
                defaults,
            )

    def list_panelists(self) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            self._ensure_panelists_table(conn)
            rows = conn.execute("SELECT * FROM panelists ORDER BY created_at ASC;").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["availability"] = json.loads(d.pop("availability_json", "[]"))
                out.append(d)
            return out

    def add_panelist(self, name: str, role: str, email: Optional[str] = None) -> Dict[str, Any]:
        import uuid as _uuid

        pid = f"pan_{_uuid.uuid4().hex[:8]}"
        avail = ["0010000", "0100100", "0001000"]
        with self.connection() as conn:
            self._ensure_panelists_table(conn)
            conn.execute(
                """
                INSERT INTO panelists (panelist_id, name, role, email, availability_json, created_at)
                VALUES (?, ?, ?, ?, ?, datetime('now'));
                """,
                (pid, name.strip(), role.strip(), (email or "").strip() or None, json.dumps(avail)),
            )
        return {"panelist_id": pid, "name": name.strip(), "role": role.strip(), "email": email, "availability": avail}

