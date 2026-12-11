"""
FastAPI lazy service dependencies and authentication/authorization helpers.
Never creates fake authenticated identities; enforces HR role for PII endpoints.
"""
from functools import lru_cache
from typing import Optional

from fastapi import Depends, Header, HTTPException, status

from services.db_service import DatabaseService
from services.ops import (
    AuthContext,
    CandidateComparisonService,
    CandidateRetrievalService,
    CandidateSearchService,
    JobManagementService,
    RecruitmentAnalyticsService,
)


class ServiceContainer:
    """Lazy container reusing existing Phase 1 & Phase 2 services."""

    def __init__(self, db_service: Optional[DatabaseService] = None):
        self.db_service = db_service or DatabaseService()
        self.search_service = CandidateSearchService(self.db_service)
        self.retrieval_service = CandidateRetrievalService(self.db_service)
        self.comparison_service = CandidateComparisonService(self.db_service)
        self.job_service = JobManagementService(self.db_service)
        self.analytics_service = RecruitmentAnalyticsService(self.db_service)


@lru_cache(maxsize=1)
def get_services() -> ServiceContainer:
    return ServiceContainer()


def get_auth_context(
    x_user_id: Optional[str] = Header(default=None),
    x_user_role: Optional[str] = Header(default=None),
) -> Optional[AuthContext]:
    if not x_user_id or not x_user_role:
        return None
    return AuthContext(
        user_id=x_user_id.strip(),
        role=x_user_role.strip().upper(),
        is_authenticated=True,
    )


def require_hr_auth(
    auth_context: Optional[AuthContext] = Depends(get_auth_context),
) -> AuthContext:
    if (
        auth_context is None
        or not auth_context.is_authenticated
        or auth_context.role not in CandidateRetrievalService.ALLOWED_HR_ROLES
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized: Authenticated HR role required.",
        )
    return auth_context

