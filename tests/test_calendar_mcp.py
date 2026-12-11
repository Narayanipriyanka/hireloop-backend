"""
Phase 4.7: Google Calendar & Google Meet MCP Server Unit Tests.
Uses mocked httpx.Client, mocked ResumeRetriever, and temporary SQLite DBs.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from api.dependencies import ServiceContainer
import mcp_servers.calendar_server as cal_srv
from rag.retriever import RetrievedChunk
from services.db_service import DatabaseService
from services.google_calendar_service import GoogleCalendarService


class TestCalendarMCP(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_cal_mcp.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        self.mock_http = MagicMock()
        self.cal_service = GoogleCalendarService(
            db_service=self.db,
            http_client=self.mock_http,
            access_token="mock-oauth-token",
        )
        self.mock_retriever = MagicMock()
        self.mock_retriever.retrieve.return_value = [
            RetrievedChunk(
                chunk_text="Contact: arjun.gadeja@example.com | +91-90000-10001",
                candidate_id="cand_arjun",
                source_filename="arjun_resume.pdf",
                page_number=1,
                distance=0.1,
                relevance_score=0.92,
            )
        ]

        self._orig_get_services = cal_srv.get_services
        self._orig_get_cal = cal_srv._get_calendar_service
        self._orig_get_ret = cal_srv._get_retriever
        self.container = ServiceContainer(db_service=self.db)
        cal_srv.get_services = lambda: self.container
        cal_srv._get_calendar_service = lambda: self.cal_service
        cal_srv._get_retriever = lambda: self.mock_retriever

    def tearDown(self):
        cal_srv.get_services = self._orig_get_services
        cal_srv._get_calendar_service = self._orig_get_cal
        cal_srv._get_retriever = self._orig_get_ret
        self.tmp_dir.cleanup()

    def _mock_freebusy(self, busy_list):
        resp = MagicMock()
        resp.json.return_value = {"calendars": {"primary": {"busy": busy_list}}}
        resp.raise_for_status.return_value = None
        self.mock_http.post.return_value = resp

    def test_tools_registered_and_auth_enforced(self):
        names = [t.name for t in cal_srv.calendar_mcp._tool_manager.list_tools()]
        for expected in [
            "check_calendar_availability",
            "get_calendar_events",
            "prepare_interview_event",
            "create_interview_event",
            "get_interview_event_status",
        ]:
            self.assertIn(expected, names)

        # Unauthenticated & non-HR rejected
        self.assertFalse(cal_srv.check_calendar_availability("2026-12-01T11:00:00+05:30", "2026-12-01T11:30:00+05:30", "Asia/Kolkata")["authorized"])
        self.assertFalse(cal_srv.check_calendar_availability("2026-12-01T11:00:00+05:30", "2026-12-01T11:30:00+05:30", "Asia/Kolkata", user_id="u1", user_role="GUEST")["authorized"])

    def test_availability_conflicts_failure_and_validation(self):
        self._mock_freebusy([])
        ok = cal_srv.check_calendar_availability("2026-12-01T11:00:00+05:30", "2026-12-01T11:30:00+05:30", "Asia/Kolkata", user_id="hr1", user_role="HR_RECRUITER")
        self.assertTrue(ok["available"])

        self._mock_freebusy([{"start": "2026-12-01T11:00:00+05:30", "end": "2026-12-01T11:30:00+05:30"}])
        busy = cal_srv.check_calendar_availability("2026-12-01T11:00:00+05:30", "2026-12-01T11:30:00+05:30", "Asia/Kolkata", user_id="hr1", user_role="HR_RECRUITER")
        self.assertFalse(busy["available"])
        self.assertEqual(len(busy["conflicts"]), 1)

        # API failure never reports available
        self.mock_http.post.side_effect = RuntimeError("Network down")
        fail = cal_srv.check_calendar_availability("2026-12-01T11:00:00+05:30", "2026-12-01T11:30:00+05:30", "Asia/Kolkata", user_id="hr1", user_role="HR_RECRUITER")
        self.assertFalse(fail["available"])
        self.mock_http.post.side_effect = None

        # Invalid datetime / timezone
        bad_tz = cal_srv.check_calendar_availability("2026-12-01T11:00:00", "2026-12-01T11:30:00", "Invalid/Zone", user_id="hr1", user_role="HR_RECRUITER")
        self.assertIn("Invalid timezone", bad_tz["error"])

    def test_prepare_approve_create_idempotency_and_status(self):
        self._mock_freebusy([])
        prep = cal_srv.prepare_interview_event(
            candidate_id="cand_arjun",
            candidate_name="Arjun Gadeja",
            start_datetime="2026-12-01T11:00:00+05:30",
            duration_minutes=30,
            timezone="Asia/Kolkata",
            operation_id="op-cal-1",
            user_id="hr1",
            user_role="HR_RECRUITER",
        )
        prop = prep["proposal"]
        self.assertEqual(prop["status"], "PENDING_HUMAN_APPROVAL")
        self.assertEqual(prop["verified_candidate_email"], "arjun.gadeja@example.com")
        self.assertEqual(prop["source_filename"], "arjun_resume.pdf")
        self.assertEqual(prop["source_page"], 1)

        # Creation without approval rejected
        no_app = cal_srv.create_interview_event(prop["proposal_id"], approval_ref="", operation_id="op-cal-1", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(no_app["status"], "REJECTED")

        # Creation with approval succeeds + generates Meet link
        fb_resp = MagicMock()
        fb_resp.json.return_value = {"calendars": {"primary": {"busy": []}}}
        fb_resp.raise_for_status.return_value = None
        ev_resp = MagicMock()
        ev_resp.json.return_value = {
            "id": "evt_123",
            "htmlLink": "https://calendar.google.com/event?eid=123",
            "hangoutLink": "https://meet.google.com/abc-defg-hij",
        }
        ev_resp.raise_for_status.return_value = None
        self.mock_http.post.side_effect = [fb_resp, ev_resp]

        created = cal_srv.create_interview_event(prop["proposal_id"], approval_ref="APP-HR1-001", operation_id="op-cal-1", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(created["status"], "CREATED")
        self.assertEqual(created["event_id"], "evt_123")
        self.assertEqual(created["meet_link"], "https://meet.google.com/abc-defg-hij")

        # Duplicate operation_id returns existing event without calling Google API again
        self.mock_http.post.side_effect = None
        self.mock_http.post.reset_mock()
        dup = cal_srv.create_interview_event(prop["proposal_id"], approval_ref="APP-HR1-001", operation_id="op-cal-1", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(dup["event_id"], "evt_123")
        self.mock_http.post.assert_not_called()

        # Verify event status
        get_resp = MagicMock()
        get_resp.json.return_value = {"id": "evt_123", "status": "confirmed", "hangoutLink": "https://meet.google.com/abc-defg-hij", "start": {"dateTime": "2026-12-01T11:00:00+05:30"}}
        get_resp.raise_for_status.return_value = None
        self.mock_http.get.return_value = get_resp
        st_res = cal_srv.get_interview_event_status("evt_123", user_id="hr1", user_role="HR_RECRUITER")
        self.assertTrue(st_res["exists"])
        self.assertTrue(st_res["conference_ready"])


if __name__ == "__main__":
    unittest.main()

