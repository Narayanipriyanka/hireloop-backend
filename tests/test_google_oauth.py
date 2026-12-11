"""
Phase 5.3.1: Real Google OAuth Integration Unit Tests (Mocked HTTP, Isolated SQLite).
"""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlparse

from cryptography.fernet import Fernet
import httpx

from services.db_service import DatabaseService
from services.email_service import EmailService
from services.google_calendar_service import GoogleCalendarService
from services.google_oauth_service import GOOGLE_SCOPES, GoogleOAuthService


class TestGoogleOAuthService(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "google_tokens.db"
        self.key = Fernet.generate_key()
        self.svc = GoogleOAuthService(
            client_id="g-client-id",
            client_secret="g-client-secret",
            redirect_uri="http://localhost:8501/oauth2callback",
            db_path=self.db_path,
            encryption_key=self.key,
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_authorize_url_scopes_and_offline_access(self):
        url = self.svc.build_authorize_url("hr-user-1")
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        self.assertEqual(parsed.netloc, "accounts.google.com")
        self.assertEqual(qs["access_type"], ["offline"])
        self.assertEqual(qs["response_type"], ["code"])
        self.assertEqual(qs["redirect_uri"], ["http://localhost:8501/oauth2callback"])
        self.assertEqual(set(qs["scope"][0].split()), set(GOOGLE_SCOPES))
        self.assertTrue(len(qs["state"][0]) > 20)

    def test_02_callback_token_exchange_and_encryption_at_rest(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]

        mock_http = MagicMock()
        mock_http.post.return_value = httpx.Response(
            200,
            request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
            json={
                "access_token": "ya29.secret-access",
                "refresh_token": "1//secret-refresh",
                "expires_in": 3600,
                "scope": " ".join(GOOGLE_SCOPES),
            },
        )
        res = self.svc.complete_callback(
            code="auth-code-1", state=state, expected_user_id="hr-user-1", http_client=mock_http
        )
        self.assertTrue(res["connected"])
        self.assertTrue(res["has_refresh_token"])

        # Verify raw tokens are NOT stored in plaintext in SQLite
        raw_bytes = self.db_path.read_bytes()
        self.assertNotIn(b"ya29.secret-access", raw_bytes)
        self.assertNotIn(b"1//secret-refresh", raw_bytes)

        # Replay protection: reusing same state fails
        with self.assertRaises(ValueError):
            self.svc.complete_callback(code="auth-code-1", state=state, expected_user_id="hr-user-1", http_client=mock_http)

    def test_03_cross_user_state_rejected(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        with self.assertRaises(PermissionError):
            self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-2")

    def test_04_missing_required_scope_rejected(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        mock_http = MagicMock()
        mock_http.post.return_value = httpx.Response(
            200,
            request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
            json={"access_token": "ya29.partial", "expires_in": 3600, "scope": "https://www.googleapis.com/auth/gmail.send"},
        )
        with self.assertRaises(PermissionError):
            self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-1", http_client=mock_http)

    def test_05_user_isolation(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        mock_http = MagicMock()
        mock_http.post.return_value = httpx.Response(
            200,
            request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
            json={"access_token": "ya29.u1", "refresh_token": "1//u1", "expires_in": 3600, "scope": " ".join(GOOGLE_SCOPES)},
        )
        self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-1", http_client=mock_http)
        self.assertEqual(self.svc.get_valid_access_token("hr-user-1"), "ya29.u1")
        with self.assertRaises(PermissionError):
            self.svc.get_valid_access_token("hr-user-2")

    def test_06_token_refresh_when_expired(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        mock_http = MagicMock()
        mock_http.post.side_effect = [
            httpx.Response(
                200,
                request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
                json={"access_token": "ya29.old", "refresh_token": "1//ref", "expires_in": 10, "scope": " ".join(GOOGLE_SCOPES)},
            ),
            httpx.Response(
                200,
                request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
                json={"access_token": "ya29.new", "expires_in": 3600},
            ),
        ]
        self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-1", http_client=mock_http)
        token = self.svc.get_valid_access_token("hr-user-1", http_client=mock_http)
        self.assertEqual(token, "ya29.new")

    def test_07_missing_refresh_token_when_expired(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        mock_http = MagicMock()
        mock_http.post.return_value = httpx.Response(
            200,
            request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
            json={"access_token": "ya29.old", "expires_in": 10, "scope": " ".join(GOOGLE_SCOPES)},
        )
        self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-1", http_client=mock_http)
        with self.assertRaises(PermissionError):
            self.svc.get_valid_access_token("hr-user-1", http_client=mock_http)

    def test_08_revoked_refresh_token_disconnects_user(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        mock_http = MagicMock()
        mock_http.post.side_effect = [
            httpx.Response(
                200,
                request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
                json={"access_token": "ya29.old", "refresh_token": "1//revoked", "expires_in": 10, "scope": " ".join(GOOGLE_SCOPES)},
            ),
            httpx.Response(
                400,
                request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
                json={"error": "invalid_grant"},
            ),
        ]
        self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-1", http_client=mock_http)
        with self.assertRaises(PermissionError):
            self.svc.get_valid_access_token("hr-user-1", http_client=mock_http)
        self.assertFalse(self.svc.get_connection_status("hr-user-1")["connected"])

    def test_09_calendar_and_email_services_use_oauth_service(self):
        url = self.svc.build_authorize_url("hr-user-1")
        state = parse_qs(urlparse(url).query)["state"][0]
        mock_http = MagicMock()
        mock_http.post.return_value = httpx.Response(
            200,
            request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
            json={"access_token": "ya29.live-mock", "refresh_token": "1//ref", "expires_in": 3600, "scope": " ".join(GOOGLE_SCOPES)},
        )
        self.svc.complete_callback(code="c1", state=state, expected_user_id="hr-user-1", http_client=mock_http)

        rec_db = DatabaseService(db_path=Path(self.tmpdir.name) / "rec.db")
        cal = GoogleCalendarService(rec_db, oauth_service=self.svc, user_id="hr-user-1")
        email = EmailService(rec_db, oauth_service=self.svc, user_id="hr-user-1")
        self.assertEqual(cal._headers()["Authorization"], "Bearer ya29.live-mock")
        self.assertEqual(email._headers()["Authorization"], "Bearer ya29.live-mock")


if __name__ == "__main__":
    unittest.main()

