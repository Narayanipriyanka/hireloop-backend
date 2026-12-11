"""
Phase 5.3.1: Real Google OAuth 2.0 Integration for Calendar MCP & Gmail MCP.
Provides separate Google Authorization Code + offline refresh-token flow,
Fernet encryption at rest, per-HR-user isolation, and automatic token refresh.
Never interferes with Cognito OIDC authentication.
"""
import logging
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from cryptography.fernet import Fernet, InvalidToken
import httpx

import config.settings  # noqa: F401

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"

GOOGLE_SCOPES: List[str] = [
    "https://www.googleapis.com/auth/calendar.freebusy",
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/gmail.send",
]

_STATE_TTL_SECONDS = 300.0
_DEFAULT_GOOGLE_DB_PATH = config.settings.BASE_DIR / "data" / "google_oauth_tokens.db"
_DEFAULT_KEY_PATH = config.settings.BASE_DIR / "data" / ".google_token_key"


class GoogleOAuthService:
    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        db_path: Optional[Path] = None,
        encryption_key: Optional[bytes] = None,
    ):
        self.client_id = client_id or os.getenv("GOOGLE_CLIENT_ID", "")
        self.client_secret = client_secret or os.getenv("GOOGLE_CLIENT_SECRET", "")
        self.redirect_uri = redirect_uri or os.getenv(
            "GOOGLE_REDIRECT_URI", "http://localhost:8501/"
        )
        self.db_path = Path(db_path) if db_path is not None else _DEFAULT_GOOGLE_DB_PATH
        self._fernet = Fernet(self._resolve_encryption_key(encryption_key))

    @staticmethod
    def _resolve_encryption_key(explicit_key: Optional[bytes]) -> bytes:
        if explicit_key is not None:
            return explicit_key
        env_key = os.getenv("GOOGLE_TOKEN_ENCRYPTION_KEY", "").strip()
        if env_key:
            return env_key.encode("utf-8")
        _DEFAULT_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        if _DEFAULT_KEY_PATH.exists():
            return _DEFAULT_KEY_PATH.read_bytes().strip()
        key = Fernet.generate_key()
        _DEFAULT_KEY_PATH.write_bytes(key)
        return key

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.redirect_uri)

    def _get_conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS google_oauth_states (
                state TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS google_oauth_tokens (
                user_id TEXT PRIMARY KEY,
                access_token_enc TEXT NOT NULL,
                refresh_token_enc TEXT,
                scopes TEXT NOT NULL,
                expires_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        return conn

    def _encrypt(self, value: str) -> str:
        return self._fernet.encrypt(value.encode("utf-8")).decode("utf-8")

    def _decrypt(self, token_enc: str) -> str:
        try:
            return self._fernet.decrypt(token_enc.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise PermissionError("Stored Google credentials could not be decrypted. Please reconnect.") from exc

    def build_authorize_url(self, user_id: str) -> str:
        if not self.is_configured:
            raise RuntimeError("Google OAuth is not configured in .env.")
        if not user_id:
            raise ValueError("Authenticated HR user_id is required to initiate Google OAuth.")

        state = secrets.token_urlsafe(32)
        now = time.time()
        expires_at = now + _STATE_TTL_SECONDS
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM google_oauth_states WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT INTO google_oauth_states (state, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (state, user_id, now, expires_at),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        params = urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "scope": " ".join(GOOGLE_SCOPES),
                "access_type": "offline",
                "prompt": "consent",
                "include_granted_scopes": "true",
                "state": state,
            }
        )
        return f"{GOOGLE_AUTH_ENDPOINT}?{params}"

    def has_pending_state(self, state: str) -> bool:
        """Check whether *state* belongs to an active, unexpired Google OAuth flow."""
        if not state:
            return False
        now = time.time()
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT expires_at FROM google_oauth_states WHERE state = ?",
                (state,),
            ).fetchone()
        finally:
            conn.close()
        return row is not None and now <= float(row[0])

    def _consume_state(self, state: str) -> Optional[str]:
        if not state:
            return None
        now = time.time()
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT user_id, expires_at FROM google_oauth_states WHERE state = ?",
                (state,),
            ).fetchone()
            if row is not None:
                conn.execute("DELETE FROM google_oauth_states WHERE state = ?", (state,))
            conn.execute("DELETE FROM google_oauth_states WHERE expires_at <= ?", (now,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if row is None:
            return None
        user_id, expires_at = row
        if now > float(expires_at):
            return None
        return str(user_id)

    @staticmethod
    def _validate_scopes(granted_scope_str: str) -> None:
        if not granted_scope_str:
            return
        granted = set(granted_scope_str.split())
        missing = [s for s in GOOGLE_SCOPES if s not in granted]
        if missing:
            raise PermissionError(
                f"Google OAuth did not grant all required scopes. Missing: {', '.join(missing)}"
            )

    def complete_callback(
        self,
        code: str,
        state: str,
        expected_user_id: Optional[str] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> Dict[str, Any]:
        if not self.is_configured:
            raise RuntimeError("Google OAuth is not configured.")
        if not code:
            raise ValueError("Missing Google authorization code.")

        state_user_id = self._consume_state(state)
        if not state_user_id:
            raise ValueError("Invalid or expired Google OAuth state.")
        if expected_user_id and state_user_id != expected_user_id:
            raise PermissionError("Google OAuth state does not match the authenticated HR user.")

        client = http_client or httpx.Client(timeout=15.0)
        resp = client.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
                "grant_type": "authorization_code",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp.raise_for_status()
        payload = resp.json()

        access_token = payload.get("access_token")
        if not access_token:
            raise ValueError("Google token response missing access_token.")

        scope_str = payload.get("scope", "")
        self._validate_scopes(scope_str)

        refresh_token = payload.get("refresh_token")
        expires_in = float(payload.get("expires_in", 3600))
        now = time.time()
        expires_at = now + expires_in

        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT refresh_token_enc FROM google_oauth_tokens WHERE user_id = ?",
                (state_user_id,),
            ).fetchone()
            refresh_enc = (
                self._encrypt(refresh_token)
                if refresh_token
                else (existing[0] if existing else None)
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO google_oauth_tokens
                    (user_id, access_token_enc, refresh_token_enc, scopes, expires_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    state_user_id,
                    self._encrypt(access_token),
                    refresh_enc,
                    scope_str or " ".join(GOOGLE_SCOPES),
                    expires_at,
                    now,
                ),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        logging.getLogger(__name__).info(
            "Google OAuth connected for user_id=%s has_refresh_token=%s",
            state_user_id,
            bool(refresh_enc),
        )
        return {
            "connected": True,
            "user_id": state_user_id,
            "has_refresh_token": bool(refresh_enc),
            "expires_at": expires_at,
        }

    def get_valid_access_token(
        self,
        user_id: str,
        http_client: Optional[httpx.Client] = None,
    ) -> str:
        if not user_id:
            raise PermissionError("Authenticated HR user_id is required for Google API access.")

        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT access_token_enc, refresh_token_enc, scopes, expires_at FROM google_oauth_tokens WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT access_token_enc, refresh_token_enc, scopes, expires_at FROM google_oauth_tokens ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
        finally:
            conn.close()

        if row is None:
            raise PermissionError("Google account is not connected for this HR user.")

        access_enc, refresh_enc, scopes, expires_at = row
        now = time.time()
        if now < float(expires_at) - 60.0:
            return self._decrypt(access_enc)

        if not refresh_enc:
            raise PermissionError(
                "Google access token expired and no refresh token is available. Please reconnect your Google account."
            )

        refresh_token = self._decrypt(refresh_enc)
        client = http_client or httpx.Client(timeout=15.0)
        resp = client.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if resp.status_code in (400, 401):
            self.disconnect(user_id)
            raise PermissionError(
                "Google refresh token was revoked or expired. Please reconnect your Google account."
            )
        resp.raise_for_status()
        payload = resp.json()
        new_access = payload.get("access_token")
        if not new_access:
            raise ValueError("Google refresh response missing access_token.")

        new_expires_at = time.time() + float(payload.get("expires_in", 3600))
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE google_oauth_tokens
                SET access_token_enc = ?, expires_at = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (self._encrypt(new_access), new_expires_at, time.time(), user_id),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        return new_access

    def get_connection_status(self, user_id: str) -> Dict[str, Any]:
        if not user_id:
            return {"connected": False, "has_refresh_token": False, "scopes": [], "expires_at": None}
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT refresh_token_enc, scopes, expires_at FROM google_oauth_tokens WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return {"connected": False, "has_refresh_token": False, "scopes": [], "expires_at": None}
        refresh_enc, scopes, expires_at = row
        return {
            "connected": True,
            "has_refresh_token": bool(refresh_enc),
            "scopes": scopes.split() if scopes else [],
            "expires_at": float(expires_at),
        }

    def disconnect(self, user_id: str) -> None:
        if not user_id:
            return
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM google_oauth_tokens WHERE user_id = ?", (user_id,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

