"""
Phase 5.2: HR Authentication & Authorization Foundation.
Modular OIDC / AWS Cognito Authorization Code + PKCE + JWKS ID token verification.
Never trusts client-supplied roles or unverified emails.
"""
import base64
from datetime import datetime, timezone
import hashlib
import logging
import os
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional, Set
from urllib.parse import urlencode

import time

import jwt
import httpx

import config.settings  # noqa: F401  # Ensures .env is loaded before reading os.getenv
from services.ops.candidate_retrieval_service import AuthContext

# Short-lived, single-use server-side store for pending OAuth PKCE/nonce flows
# Persisted in SQLite so transactions survive Streamlit WebSocket resets,
# reruns, and process restarts without relying on a global dict alone.
_OAUTH_FLOW_TTL_SECONDS = 300.0
_DEFAULT_OAUTH_DB_PATH = config.settings.BASE_DIR / "data" / "oauth_transactions.db"


ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "HR_VIEWER": {"read_non_pii"},
    "HR_RECRUITER": {"read_non_pii", "read_pii", "prepare_interview", "approve_hr_ops"},
    "HR_ADMIN": {"read_non_pii", "read_pii", "prepare_interview", "approve_hr_ops", "manage_hr"},
    "SUPER_ADMIN": {"platform_admin"},  # Explicitly excludes tenant candidate PII
}


def has_permission(auth_context: Optional[AuthContext], permission: str) -> bool:
    if auth_context is None or not auth_context.is_authenticated:
        return False
    if auth_context.expires_at is not None:
        if datetime.now(timezone.utc).timestamp() >= auth_context.expires_at:
            return False
    return permission in ROLE_PERMISSIONS.get(auth_context.role, set())


class AuthService:
    def __init__(
        self,
        region: Optional[str] = None,
        user_pool_id: Optional[str] = None,
        client_id: Optional[str] = None,
        domain: Optional[str] = None,
        redirect_uri: Optional[str] = None,
    ):
        self.region = region or os.getenv("COGNITO_REGION", "")
        self.user_pool_id = user_pool_id or os.getenv("COGNITO_USER_POOL_ID", "")
        self.client_id = client_id or os.getenv("COGNITO_CLIENT_ID", "")
        self.domain = domain or os.getenv("COGNITO_DOMAIN", "")
        self.redirect_uri = redirect_uri or os.getenv("COGNITO_REDIRECT_URI", "http://localhost:8501/")
        if not (self.region and self.user_pool_id and self.client_id and self.domain):
            from dotenv import load_dotenv
            load_dotenv(config.settings.BASE_DIR / ".env", override=True)
            self.region = region or os.getenv("COGNITO_REGION", "")
            self.user_pool_id = user_pool_id or os.getenv("COGNITO_USER_POOL_ID", "")
            self.client_id = client_id or os.getenv("COGNITO_CLIENT_ID", "")
            self.domain = domain or os.getenv("COGNITO_DOMAIN", "")
            self.redirect_uri = redirect_uri or os.getenv("COGNITO_REDIRECT_URI", "http://localhost:8501/")

    @property
    def is_configured(self) -> bool:
        return bool(self.region and self.user_pool_id and self.client_id and self.domain)

    @property
    def issuer(self) -> str:
        return f"https://cognito-idp.{self.region}.amazonaws.com/{self.user_pool_id}"

    @property
    def jwks_url(self) -> str:
        return f"{self.issuer}/.well-known/jwks.json"

    @staticmethod
    def _get_oauth_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
        path = Path(db_path) if db_path is not None else _DEFAULT_OAUTH_DB_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=10.0, isolation_level=None)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS oauth_transactions (
                state TEXT PRIMARY KEY,
                code_verifier TEXT NOT NULL,
                nonce TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        return conn

    @staticmethod
    def register_oauth_flow(
        state: str,
        code_verifier: str,
        nonce: str,
        db_path: Optional[Path] = None,
        ttl_seconds: float = _OAUTH_FLOW_TTL_SECONDS,
    ) -> None:
        if not state or not code_verifier or not nonce:
            raise ValueError("OAuth transaction requires state, code_verifier, and nonce.")
        now = time.time()
        expires_at = now + ttl_seconds
        conn = AuthService._get_oauth_db(db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM oauth_transactions WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT OR REPLACE INTO oauth_transactions
                    (state, code_verifier, nonce, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (state, code_verifier, nonce, now, expires_at),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @staticmethod
    def consume_oauth_flow(
        state: str,
        db_path: Optional[Path] = None,
    ) -> Optional[tuple[str, str]]:
        if not state:
            return None
        now = time.time()
        conn = AuthService._get_oauth_db(db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT code_verifier, nonce, expires_at FROM oauth_transactions WHERE state = ?",
                (state,),
            ).fetchone()
            if row is not None:
                conn.execute("DELETE FROM oauth_transactions WHERE state = ?", (state,))
            conn.execute("DELETE FROM oauth_transactions WHERE expires_at <= ?", (now,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if row is None:
            return None
        verifier, nonce, expires_at = row
        if now > float(expires_at):
            return None
        return str(verifier), str(nonce)

    @staticmethod
    def generate_pkce_pair() -> tuple[str, str]:
        verifier = secrets.token_urlsafe(64)
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        return verifier, challenge

    def build_authorize_url(
        self,
        state: str,
        nonce: str,
        code_challenge: str,
        identity_provider: Optional[str] = "Google",
    ) -> str:
        if not self.is_configured:
            raise RuntimeError("AWS Cognito OIDC is not configured.")
        query = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        if identity_provider:
            query["identity_provider"] = identity_provider
        return f"{self.domain.rstrip('/')}/oauth2/authorize?{urlencode(query)}"

    def build_logout_url(self, logout_uri: Optional[str] = None) -> str:
        """
        Build the Cognito /logout endpoint URL.

        IMPORTANT: For this to redirect back to the app (instead of Cognito's
        own /login page), the logout_uri MUST be listed in the Cognito App
        Client's "Allowed sign-out URLs" in the AWS Console.
        """
        if not self.is_configured:
            raise RuntimeError("AWS Cognito OIDC is not configured.")
        target = logout_uri or self.redirect_uri
        params = urlencode({
            "client_id": self.client_id,
            "logout_uri": target,
        })
        return f"{self.domain.rstrip('/')}/logout?{params}"

    def verify_id_token(
        self,
        id_token: str,
        signing_key: Any,
        expected_nonce: Optional[str] = None,
    ) -> AuthContext:
        """
        Verify OIDC ID token signature, issuer, audience, expiry, nonce, and email_verified.
        Derives role strictly from verified server-side claims.
        """
        claims = jwt.decode(
            id_token,
            key=signing_key,
            algorithms=["RS256"],
            audience=self.client_id,
            issuer=self.issuer,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )

        if expected_nonce is not None and claims.get("nonce") != expected_nonce:
            raise ValueError("Invalid OIDC nonce.")

        if not claims.get("email_verified", False):
            raise PermissionError("User email is not verified.")

        groups = claims.get("cognito:groups") or []
        role = "UNAUTHORIZED"
        for candidate_role in ("HR_ADMIN", "HR_RECRUITER", "HR_VIEWER", "SUPER_ADMIN"):
            if candidate_role in groups:
                role = candidate_role
                break

        identities = claims.get("identities")
        providers = [
            item.get("providerName")
            for item in identities
            if isinstance(item, dict) and item.get("providerName")
        ] if isinstance(identities, list) else []
        has_provider_user_id = any(
            isinstance(item, dict) and bool(item.get("userId"))
            for item in identities
        ) if isinstance(identities, list) else False
        logging.getLogger(__name__).info(
            "OIDC ID token verified: iss=%s has_identities=%s providers=%s has_provider_user_id=%s has_sub=%s email_verified=%s has_groups=%s assigned_role=%s",
            claims.get("iss"),
            bool(identities),
            providers,
            has_provider_user_id,
            bool(claims.get("sub")),
            bool(claims.get("email_verified")),
            bool(groups),
            role,
        )

        return AuthContext(
            user_id=str(claims["sub"]),
            role=role,
            is_authenticated=True,
            email=claims.get("email"),
            email_verified=bool(claims.get("email_verified")),
            tenant_id=claims.get("custom:tenant_id"),
            expires_at=float(claims["exp"]),
        )

    def exchange_code_for_tokens(
        self,
        code: str,
        code_verifier: str,
        http_client: Optional[httpx.Client] = None,
    ) -> Dict[str, Any]:
        if not self.is_configured:
            raise RuntimeError("AWS Cognito OIDC is not configured.")
        client = http_client or httpx.Client(timeout=15.0)
        resp = client.post(
            f"{self.domain.rstrip('/')}/oauth2/token",
            data={
                "grant_type": "authorization_code",
                "client_id": self.client_id,
                "code": code,
                "redirect_uri": self.redirect_uri,
                "code_verifier": code_verifier,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp.raise_for_status()
        return resp.json()

    def complete_oauth_callback(
        self,
        code: str,
        state: str,
        expected_state: str,
        code_verifier: str,
        expected_nonce: str,
        signing_key: Any = None,
        http_client: Optional[httpx.Client] = None,
    ) -> AuthContext:
        if not state or not expected_state or not secrets.compare_digest(state, expected_state):
            raise ValueError("Invalid OAuth state.")
        tokens = self.exchange_code_for_tokens(code=code, code_verifier=code_verifier, http_client=http_client)
        id_token = tokens.get("id_token")
        if not id_token:
            raise ValueError("Missing id_token in token response.")
        if signing_key is None:
            jwk_client = jwt.PyJWKClient(self.jwks_url)
            signing_key = jwk_client.get_signing_key_from_jwt(id_token).key
        return self.verify_id_token(id_token=id_token, signing_key=signing_key, expected_nonce=expected_nonce)

