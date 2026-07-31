"""
Real MCP client wired to the AgentCore Gateway created by setup_gateway.py.
Exposes three plain functions (create_smax_ticket, get_calendar_events,
send_jabber_message) that safety_agent.py and operations_agent.py wrap as
tools; each one calls through the Gateway to our mock Lambda.

The Cognito client secret is the one real credential here, so it lives
outside source control. It resolves in this order: the COGNITO_CLIENT_SECRET
env var, then the Parameter Store SecureString setup_gateway.py writes, then
the gitignored agents/gateway_secrets.py (last-resort fallback). The
env-var and Parameter Store legs are handled by aws_config.get_config.
"""
import time
import uuid
import requests
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamablehttp_client
from aws_config import (
    REGION,
    GATEWAY_URL,
    COGNITO_DOMAIN,
    COGNITO_CLIENT_ID,
    get_config,
)

# env var -> SSM SecureString -> gateway_secrets.py, in that order.
COGNITO_CLIENT_SECRET = get_config("COGNITO_CLIENT_SECRET")
if not COGNITO_CLIENT_SECRET:
    try:
        from gateway_secrets import COGNITO_CLIENT_SECRET
    except ImportError:
        raise RuntimeError(
            "No Cognito client secret found. setup_gateway.py writes it to "
            "Parameter Store as a SecureString; otherwise export "
            "COGNITO_CLIENT_SECRET, or create agents/gateway_secrets.py with the "
            "value from setup_gateway.py's printout."
        )
SCOPE_STRING = "nns-agentcore-gateway-id/gateway:read nns-agentcore-gateway-id/gateway:write"

_cached_token = None
_cached_token_expiry = 0.0

# suffix -> full Gateway tool name (e.g. "create_ticket" ->
# "MockCompanyToolsLambda___create_ticket"). Filled by the first call so
# later calls skip the list_tools round trip.
_cached_tool_names: dict = {}

# The MCP client defaults to a 30s connect and a 300s SSE read timeout. Five
# minutes is not a timeout in a chat UI, it's a hang: the user watches a
# "Thinking..." spinner with no way to tell whether anything is happening,
# and a turn that calls two tools can sit there for ten. These tools are a
# Lambda behind a Gateway — they answer in seconds or they are not going to.
# Failing at 20s produces a real error the agent can tell the user about.
_CONNECT_TIMEOUT_SECONDS = 10
_READ_TIMEOUT_SECONDS = 20


def _get_access_token() -> str:
    """Gets a fresh Cognito access token, reusing the cached one until it's
    close to expiring (client-credentials tokens usually last ~1 hour)."""
    global _cached_token, _cached_token_expiry
    if _cached_token and time.time() < _cached_token_expiry:
        return _cached_token

    # GovCloud Cognito uses a different domain scheme than commercial:
    # <domain>.auth-fips.<region>.amazoncognito.com (plain .auth. doesn't
    # exist there and fails DNS resolution).
    auth_host = "auth-fips" if REGION.startswith("us-gov") else "auth"
    token_url = f"https://{COGNITO_DOMAIN}.{auth_host}.{REGION}.amazoncognito.com/oauth2/token"
    response = requests.post(
        token_url,
        data={"grant_type": "client_credentials", "scope": SCOPE_STRING},
        auth=(COGNITO_CLIENT_ID, COGNITO_CLIENT_SECRET),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    _cached_token = payload["access_token"]
    _cached_token_expiry = time.time() + payload.get("expires_in", 3600) - 60
    return _cached_token


def _call_tool(tool_name_suffix: str, arguments: dict) -> str:
    """Opens a short-lived connection to the Gateway, finds the tool whose
    name ends with tool_name_suffix (AgentCore prefixes each tool's name
    with the Gateway Target's name, e.g. "MockCompanyToolsLambda...create_ticket"),
    calls it, and returns any text result. The name lookup is cached after
    the first call, saving a list_tools round trip per action."""
    token = _get_access_token()
    client = MCPClient(
        lambda: streamablehttp_client(
            GATEWAY_URL,
            headers={"Authorization": f"Bearer {token}"},
            timeout=_CONNECT_TIMEOUT_SECONDS,
            sse_read_timeout=_READ_TIMEOUT_SECONDS,
        )
    )

    with client:
        match = _cached_tool_names.get(tool_name_suffix)
        if match is None:
            tools = client.list_tools_sync()
            for t in tools:
                for suffix in ("create_ticket", "get_calendar_events", "send_jabber_message"):
                    if t.tool_name.endswith(suffix):
                        _cached_tool_names[suffix] = t.tool_name
            match = _cached_tool_names.get(tool_name_suffix)
            if match is None:
                available = [t.tool_name for t in tools]
                raise RuntimeError(f"No tool ending in '{tool_name_suffix}' found. Available tools: {available}")

        result = client.call_tool_sync(
            tool_use_id=str(uuid.uuid4()),
            name=match,
            arguments=arguments,
        )

        # Result shape can vary slightly by SDK version — handle both a
        # dict with a "content" list, or an object with a .content attribute.
        content_blocks = result.get("content", []) if isinstance(result, dict) else getattr(result, "content", [])
        texts = [block.get("text") for block in content_blocks if isinstance(block, dict) and "text" in block]
        return "\n".join(t for t in texts if t) or str(result)


def create_smax_ticket(category: str, summary: str, details: dict) -> str:
    # Our registered tool schema only takes category + summary, so fold
    # any extra details (like "location" or "priority") into the summary text.
    extra = ", ".join(f"{k}={v}" for k, v in (details or {}).items())
    full_summary = f"{summary} ({extra})" if extra else summary
    return _call_tool("create_ticket", {"category": category, "summary": full_summary})


def get_calendar_events(date: str) -> list[str]:
    result_text = _call_tool("get_calendar_events", {"date": date})
    return [result_text] if result_text else []


def send_jabber_message(recipient: str, message: str) -> None:
    _call_tool("send_jabber_message", {"recipient": recipient, "message": message})