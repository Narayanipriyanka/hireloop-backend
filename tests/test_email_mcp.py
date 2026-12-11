"""
Phase 4.8: Email MCP Server Unit Tests.
Tests end-to-end Calendar -> Email preview -> HR approval -> Gmail send -> verification
using mocked httpx.Client, mocked ResumeRetriever, and temporary SQLite DBs.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from api.dependencies import ServiceContainer
import mcp_servers.calendar_server as cal_srv
import mcp_servers.email_server as email_srv
from rag.retriever import RetrievedChunk
from services.db_service import DatabaseService
from services.email_service import EmailService
from services.google_calendar_service import GoogleCalendarService


class TestEmailMCP(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_email_mcp.db"
        self.db = DatabaseService(db_path=self.db_path)
        self.db.initialize()

        self.mock_http = MagicMock()
        self.cal_service = GoogleCalendarService(self.db, http_client=self.mock_http, access_token="mock-token")
        self.email_service = EmailService(self.db, http_client=self.mock_http, access_token="mock-token")
        self.mock_retriever = MagicMock()
        self.mock_retriever.retrieve.return_value = [
            RetrievedChunk(
                chunk_text="Email: arjun.gadeja@example.com",
                candidate_id="cand_arjun",
                source_filename="arjun_resume.pdf",
                page_number=1,
                distance=0.1,
                relevance_score=0.95,
            )
        ]

        self._orig_cal_ret = cal_srv._get_retriever
        self._orig_cal_svc = cal_srv._get_calendar_service
        self._orig_em_ret = email_srv._get_retriever
        self._orig_em_svc = email_srv._get_email_service
        cal_srv._get_retriever = lambda: self.mock_retriever
        cal_srv._get_calendar_service = lambda: self.cal_service
        email_srv._get_retriever = lambda: self.mock_retriever
        email_srv._get_email_service = lambda: self.email_service

    def tearDown(self):
        cal_srv._get_retriever = self._orig_cal_ret
        cal_srv._get_calendar_service = self._orig_cal_svc
        email_srv._get_retriever = self._orig_em_ret
        email_srv._get_email_service = self._orig_em_svc
        self.tmp_dir.cleanup()

    def test_tools_registered_and_auth_enforced(self):
        names = [t.name for t in email_srv.email_mcp._tool_manager.list_tools()]
        for expected in ["draft_interview_email", "send_interview_email", "get_email_status"]:
            self.assertIn(expected, names)

        self.assertFalse(email_srv.draft_interview_email("p1", "cand_arjun")["authorized"])
        self.assertFalse(email_srv.send_interview_email("i1", "APP-1", "op-1")["authorized"])

    def test_end_to_end_calendar_to_email_delivery_and_idempotency(self):
        # 1. Prepare & create Calendar event + Meet link
        fb = MagicMock()
        fb.json.return_value = {"calendars": {"primary": {"busy": []}}}
        fb.raise_for_status.return_value = None
        ev = MagicMock()
        ev.json.return_value = {"id": "evt_99", "htmlLink": "https://cal/99", "hangoutLink": "https://meet.google.com/xyz-123"}
        ev.raise_for_status.return_value = None
        self.mock_http.post.side_effect = [fb, fb, ev]

        prep = cal_srv.prepare_interview_event(
            "cand_arjun", "Arjun Gadeja", "2026-12-01T11:00:00+05:30", 30, "Asia/Kolkata",
            operation_id="op-e2e-cal", user_id="hr1", user_role="HR_RECRUITER",
        )
        prop_id = prep["proposal"]["proposal_id"]
        cal_srv.create_interview_event(prop_id, approval_ref="APP-CAL-1", operation_id="op-e2e-cal", user_id="hr1", user_role="HR_RECRUITER")

        # 2. Draft email preview
        draft_res = email_srv.draft_interview_email(prop_id, "cand_arjun", operation_id="op-e2e-email", user_id="hr1", user_role="HR_RECRUITER")
        draft = draft_res["draft"]
        self.assertEqual(draft["status"], "PENDING_HUMAN_APPROVAL")
        self.assertEqual(draft["recipient_email"], "arjun.gadeja@example.com")
        self.assertIn("https://meet.google.com/xyz-123", draft["body"])

        # 3. Send without approval rejected
        no_app = email_srv.send_interview_email(draft["invitation_id"], approval_ref="", operation_id="op-e2e-email", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(no_app["status"], "REJECTED")

        # 4. Send with approval -> verifies provider message ID
        gmail_resp = MagicMock()
        gmail_resp.json.return_value = {"id": "msg_gmail_777"}
        gmail_resp.raise_for_status.return_value = None
        self.mock_http.post.side_effect = [gmail_resp]

        sent = email_srv.send_interview_email(draft["invitation_id"], approval_ref="APP-EM-1", operation_id="op-e2e-email", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(sent["status"], "SENT")
        self.assertEqual(sent["provider_message_id"], "msg_gmail_777")

        # 5. Idempotency: duplicate operation_id does not resend
        self.mock_http.post.side_effect = None
        self.mock_http.post.reset_mock()
        dup = email_srv.send_interview_email(draft["invitation_id"], approval_ref="APP-EM-1", operation_id="op-e2e-email", user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(dup["provider_message_id"], "msg_gmail_777")
        self.mock_http.post.assert_not_called()

        # 6. Verify delivery status
        st = email_srv.get_email_status(draft["invitation_id"], user_id="hr1", user_role="HR_RECRUITER")
        self.assertEqual(st["status"], "SENT")
        self.assertEqual(st["provider_message_id"], "msg_gmail_777")


if __name__ == "__main__":
    unittest.main()

