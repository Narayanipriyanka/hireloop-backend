-- 002_interview_schedules.sql
-- Phase 4.7: Interview proposals, HITL approval state, and Google Calendar/Meet tracking.
-- Never stores OAuth access or refresh tokens.

CREATE TABLE IF NOT EXISTS interview_proposals (
    proposal_id TEXT PRIMARY KEY,
    operation_id TEXT NOT NULL UNIQUE,
    candidate_id TEXT NOT NULL,
    candidate_name TEXT NOT NULL,
    verified_email TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_page INTEGER,
    interviewer_id TEXT NOT NULL,
    calendar_id TEXT NOT NULL DEFAULT 'primary',
    start_datetime TEXT NOT NULL,
    end_datetime TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    timezone TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    approval_ref TEXT,
    calendar_event_id TEXT,
    event_url TEXT,
    meet_link TEXT,
    error_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interview_proposals_candidate_id ON interview_proposals(candidate_id);
CREATE INDEX IF NOT EXISTS idx_interview_proposals_operation_id ON interview_proposals(operation_id);

