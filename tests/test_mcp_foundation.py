"""
Phase 4.2: MCP Foundation Verification Tests.
Verifies MCPServer tool registration, structured Pydantic output,
and lazy service initialization synchronously.
"""
import unittest

from mcp_servers.base_server import health_status, mcp


class TestMCPFoundation(unittest.TestCase):
    def test_tool_discovery_and_health_status(self):
        tools = mcp._tool_manager.list_tools()
        tool_names = [t.name for t in tools]
        self.assertIn("health_status", tool_names)

        result = health_status()
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.server_name, "recruitment-foundation")
        self.assertTrue(result.services_ready)


if __name__ == "__main__":
    unittest.main()
