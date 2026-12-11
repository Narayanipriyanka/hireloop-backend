"""
Phase 4.2: MCP Server Foundation using the official Python MCP SDK.
Provides shared configuration, lazy service initialization, structured
tool schemas, logging, and a harmless `health_status` tool over STDIO.
"""
import logging
from typing import Optional

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from api.dependencies import ServiceContainer, get_services

logger = logging.getLogger("mcp_servers.foundation")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


class HealthStatusResponse(BaseModel):
    status: str = Field(description="Server health status")
    server_name: str = Field(description="MCP server identifier")
    services_ready: bool = Field(description="Whether lazy service container initialized")


mcp = MCPServer("recruitment-foundation")


def get_lazy_services() -> ServiceContainer:
    """Lazy-initialize shared recruitment services without duplicating DB/RAG logic."""
    return get_services()


@mcp.tool()
def health_status() -> HealthStatusResponse:
    """Return MCP server health and lazy service readiness without exposing PII."""
    try:
        services: Optional[ServiceContainer] = get_lazy_services()
        return HealthStatusResponse(
            status="ok",
            server_name="recruitment-foundation",
            services_ready=services is not None,
        )
    except Exception as exc:
        logger.error("health_status failed: %s", exc)
        return HealthStatusResponse(
            status="error",
            server_name="recruitment-foundation",
            services_ready=False,
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")

