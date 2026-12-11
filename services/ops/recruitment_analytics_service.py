"""
Recruitment Analytics Service:
Computes screening-stage metrics directly from persisted SQLite records.
Clearly distinguishes unique candidates, evaluation records, and screening runs.
"""
from typing import Any, Dict, List

from services.db_service import DatabaseService


class RecruitmentAnalyticsService:
    def __init__(self, db_service: DatabaseService):
        self.db = db_service

    def get_recruitment_summary(self) -> Dict[str, Any]:
        with self.db.connection() as conn:
            total_jobs = conn.execute("SELECT COUNT(*) FROM jobs;").fetchone()[0]
            unique_candidates = conn.execute("SELECT COUNT(DISTINCT candidate_id) FROM candidates;").fetchone()[0]
            total_runs = conn.execute("SELECT COUNT(*) FROM screening_runs;").fetchone()[0]
            total_evaluations = conn.execute("SELECT COUNT(*) FROM evaluations;").fetchone()[0]
            avg_score_row = conn.execute("SELECT AVG(overall_match_score) FROM evaluations;").fetchone()[0]
            high_match = conn.execute(
                "SELECT COUNT(DISTINCT candidate_id) FROM evaluations WHERE overall_match_score >= 80.0;"
            ).fetchone()[0]

        return {
            "total_jobs": int(total_jobs),
            "unique_candidates": int(unique_candidates),
            "total_screening_runs": int(total_runs),
            "total_evaluations": int(total_evaluations),
            "average_match_score": round(float(avg_score_row), 2) if avg_score_row is not None else 0.0,
            "high_match_candidates": int(high_match),
        }

    def get_job_statistics(self) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT j.job_id, j.job_title,
                       COUNT(DISTINCT e.candidate_id) AS unique_candidates,
                       COUNT(e.evaluation_id) AS total_evaluations,
                       COALESCE(ROUND(AVG(e.overall_match_score), 2), 0.0) AS average_score,
                       COALESCE(ROUND(MAX(e.overall_match_score), 2), 0.0) AS max_score
                FROM jobs j
                LEFT JOIN evaluations e ON j.job_id = e.job_id
                GROUP BY j.job_id
                ORDER BY j.created_at DESC;
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_screening_statistics(self) -> Dict[str, Any]:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_runs,
                       COALESCE(SUM(total_resumes_processed), 0) AS total_resumes_processed,
                       COALESCE(SUM(duplicates_skipped), 0) AS total_duplicates_skipped,
                       COALESCE(ROUND(AVG(execution_duration_seconds), 2), 0.0) AS avg_duration_seconds
                FROM screening_runs;
                """
            ).fetchone()
            return dict(row) if row is not None else {
                "total_runs": 0,
                "total_resumes_processed": 0,
                "total_duplicates_skipped": 0,
                "avg_duration_seconds": 0.0,
            }

    def get_candidate_score_distribution(self) -> Dict[str, int]:
        buckets = {"0-49": 0, "50-69": 0, "70-79": 0, "80-100": 0}
        with self.db.connection() as conn:
            rows = conn.execute("SELECT overall_match_score FROM evaluations;").fetchall()
        for row in rows:
            score = float(row["overall_match_score"])
            if score < 50.0:
                buckets["0-49"] += 1
            elif score < 70.0:
                buckets["50-69"] += 1
            elif score < 80.0:
                buckets["70-79"] += 1
            else:
                buckets["80-100"] += 1
        return buckets

    def get_screening_activity(self) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT substr(created_at, 1, 10) AS date,
                       COUNT(*) AS runs_count,
                       COALESCE(SUM(total_resumes_processed), 0) AS resumes_processed
                FROM screening_runs
                GROUP BY substr(created_at, 1, 10)
                ORDER BY date DESC;
                """
            ).fetchall()
            return [dict(r) for r in rows]

