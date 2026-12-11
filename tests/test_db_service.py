"""
Unit and integration tests for Phase 1: SQLite Persistence Foundation.
Uses temporary SQLite databases and standard library unittest.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from schemas.candidate_schema import CandidateProfile, ContactInfo
from schemas.evaluation_schema import (
    CandidateEvaluationReport,
    RequirementMatch,
    ResumeEvidence,
    ScoreBreakdown,
)
from schemas.job_schema import JobDescription, JobRequirement
from services.db_migrations import run_migrations
from services.db_service import DatabaseService
from ui.report_download import reports_to_csv, reports_to_json, reports_to_markdown


class TestDatabasePersistence(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_recruitment.db"
        self.db = DatabaseService(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _sample_jd(self) -> JobDescription:
        return JobDescription(
            job_title="Backend Python Engineer",
            department="Engineering",
            experience_level="Mid",
            mandatory_requirements=[JobRequirement(name="Python", is_mandatory=True)],
            optional_requirements=[JobRequirement(name="Docker", is_mandatory=False)],
        )

    def _sample_profile(self, name: str = "Alice Smith", email: str = "alice@example.com") -> CandidateProfile:
        return CandidateProfile(
            contact_info=ContactInfo(full_name=name, email=email),
            skills=["Python", "SQL"],
        )

    def _sample_report(self, candidate_id: str, name: str = "Alice Smith") -> CandidateEvaluationReport:
        return CandidateEvaluationReport(
            candidate_id=candidate_id,
            source_filename="alice_resume.pdf",
            candidate_name=name,
            job_title="Backend Python Engineer",
            scores=ScoreBreakdown(mandatory_score=100.0, optional_score=50.0, overall_match_score=85.0),
            matched_requirements=[
                RequirementMatch(
                    requirement_name="Python",
                    is_mandatory=True,
                    is_met=True,
                    confidence_score=0.95,
                    evidence=[ResumeEvidence(quote="5 years Python", source_file="alice_resume.pdf", page_number=1, relevance_score=0.9)],
                )
            ],
            summary="Strong Python candidate.",
        )

    def test_migrations_apply_sequentially_and_track_versions(self):
        applied = self.db.initialize()
        self.assertEqual(len(applied), 3)
        self.assertEqual([a[0] for a in applied], ["001", "002", "003"])

        # Re-running should be a no-op
        applied_again = self.db.initialize()
        self.assertEqual(applied_again, [])

        with closing(sqlite3.connect(str(self.db_path))) as conn:
            versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version;").fetchall()]
            self.assertEqual(versions, ["001", "002", "003"])

    def test_faulty_migration_rolls_back_cleanly(self):
        mig_dir = Path(self.tmp_dir.name) / "bad_migrations"
        mig_dir.mkdir(parents=True, exist_ok=True)
        (mig_dir / "001_good.sql").write_text("CREATE TABLE good_tbl (id TEXT PRIMARY KEY);", encoding="utf-8")
        (mig_dir / "002_faulty.sql").write_text(
            "CREATE TABLE partial_tbl (id TEXT PRIMARY KEY);\nINVALID SQL SYNTAX HERE;",
            encoding="utf-8",
        )

        with self.assertRaises(sqlite3.OperationalError):
            run_migrations(self.db_path, migrations_dir=mig_dir)

        with closing(sqlite3.connect(str(self.db_path))) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
            versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations;").fetchall()]

        self.assertIn("good_tbl", tables)
        self.assertNotIn("partial_tbl", tables)
        self.assertEqual(versions, ["001"])

    def test_foreign_keys_enabled_on_every_connection(self):
        self.db.initialize()
        with self.assertRaises(sqlite3.IntegrityError):
            with self.db._get_connection() as conn:
                conn.execute(
                    "INSERT INTO evaluations VALUES ('e1', 'missing_run', 'missing_job', 'missing_cand', 0, 0, 0, '{}', '2026-01-01');"
                )

    def test_idempotency_same_operation_id_vs_new_operation_id(self):
        jd = self._sample_jd()
        profile = self._sample_profile()
        report = self._sample_report("cand_1")
        cand_recs = [{"candidate_id": "cand_1", "content_hash": "hash_a", "source_filename": "a.pdf", "profile": profile}]

        run_1 = self.db.save_screening_bundle(
            operation_id="op-100",
            jd_raw_text="Python Engineer JD",
            job_desc=jd,
            candidate_records=cand_recs,
            reports=[report],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.2,
            errors={},
            execution_logs=["log1"],
        )

        # Retry with same operation_id and same payload -> returns same run_id
        run_retry = self.db.save_screening_bundle(
            operation_id="op-100",
            jd_raw_text="Python Engineer JD",
            job_desc=jd,
            candidate_records=cand_recs,
            reports=[report],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.2,
            errors={},
            execution_logs=["log1"],
        )
        self.assertEqual(run_1, run_retry)

        # Mismatched payload with same operation_id -> rejected
        with self.assertRaises(ValueError):
            self.db.save_screening_bundle(
                operation_id="op-100",
                jd_raw_text="DIFFERENT JD",
                job_desc=jd,
                candidate_records=cand_recs,
                reports=[report],
                total_resumes_processed=1,
                duplicates_skipped=0,
                execution_duration_seconds=1.2,
                errors={},
                execution_logs=["log1"],
            )

        # New operation_id with identical JD + resumes -> creates new run
        run_2 = self.db.save_screening_bundle(
            operation_id="op-200",
            jd_raw_text="Python Engineer JD",
            job_desc=jd,
            candidate_records=cand_recs,
            reports=[report],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.5,
            errors={},
            execution_logs=["log2"],
        )
        self.assertNotEqual(run_1, run_2)
        self.assertEqual(len(self.db.list_screening_runs()), 2)

    def test_updated_resume_preserves_historical_candidate_and_evaluations(self):
        jd = self._sample_jd()
        self.db.save_screening_bundle(
            operation_id="op-v1",
            jd_raw_text="JD",
            job_desc=jd,
            candidate_records=[{"candidate_id": "cand_alice", "content_hash": "hash_v1", "source_filename": "alice.pdf", "profile": self._sample_profile()}],
            reports=[self._sample_report("cand_alice")],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.0,
            errors={},
            execution_logs=[],
        )

        # Updated resume (new content_hash, same candidate_id) must not overwrite historical record
        self.db.save_screening_bundle(
            operation_id="op-v2",
            jd_raw_text="JD",
            job_desc=jd,
            candidate_records=[{"candidate_id": "cand_alice", "content_hash": "hash_v2", "source_filename": "alice_v2.pdf", "profile": self._sample_profile(name="Alice Updated")}],
            reports=[self._sample_report("cand_alice", name="Alice Updated")],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=1.0,
            errors={},
            execution_logs=[],
        )

        orig = self.db.get_candidate("cand_alice")
        self.assertIsNotNone(orig)
        self.assertEqual(orig["full_name"], "Alice Smith")
        self.assertEqual(orig["content_hash"], "hash_v1")

    def test_historical_result_restoration_ui_compatibility(self):
        jd = self._sample_jd()
        report = self._sample_report("cand_1")
        run_id = self.db.save_screening_bundle(
            operation_id="op-restore",
            jd_raw_text="JD",
            job_desc=jd,
            candidate_records=[{"candidate_id": "cand_1", "content_hash": "h1", "source_filename": "a.pdf", "profile": self._sample_profile()}],
            reports=[report],
            total_resumes_processed=1,
            duplicates_skipped=0,
            execution_duration_seconds=2.5,
            errors={},
            execution_logs=["[12:00:00] Done"],
        )

        restored = self.db.load_screening_result(run_id)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.run_id, run_id)
        self.assertEqual(restored.operation_id, "op-restore")
        self.assertEqual(len(restored.reports), 1)
        self.assertEqual(restored.reports[0].scores.overall_match_score, 85.0)

        # Verify UI export helpers accept restored reports without error
        json_out = reports_to_json(restored.reports)
        self.assertIn("Alice Smith", json.loads(json_out)[0]["candidate_name"])
        self.assertIn("Alice Smith", reports_to_csv(restored.reports))
        self.assertIn("Alice Smith", reports_to_markdown(restored.reports))

    def test_load_screening_result_missing_run_returns_none(self):
        self.db.initialize()
        self.assertIsNone(self.db.load_screening_result("non-existent-run-id"))


if __name__ == "__main__":
    unittest.main()
