-- 001_initial_schema.sql
-- Phase 1: SQLite Persistence Foundation (persistence-only, no shortlist_status)

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    jd_hash TEXT NOT NULL,
    job_title TEXT NOT NULL,
    department TEXT,
    experience_level TEXT,
    raw_text TEXT NOT NULL,
    structured_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_jd_hash ON jobs(jd_hash);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL UNIQUE,
    source_filename TEXT NOT NULL,
    full_name TEXT,
    email TEXT,
    phone TEXT,
    location TEXT,
    profile_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidates_content_hash ON candidates(content_hash);

CREATE TABLE IF NOT EXISTS screening_runs (
    run_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    payload_fingerprint TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    total_resumes_processed INTEGER NOT NULL,
    duplicates_skipped INTEGER NOT NULL,
    execution_duration_seconds REAL NOT NULL,
    errors_json TEXT NOT NULL,
    execution_logs_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES screening_runs(run_id),
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
    mandatory_score REAL NOT NULL,
    optional_score REAL NOT NULL,
    overall_match_score REAL NOT NULL,
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, candidate_id)
);

CREATE INDEX IF NOT EXISTS idx_evaluations_run_id ON evaluations(run_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_candidate_id ON evaluations(candidate_id);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    entity_id TEXT,
    details_json TEXT,
    created_at TEXT NOT NULL
);

