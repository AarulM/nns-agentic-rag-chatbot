"""
Offline tests for the Parameter Store config layer in aws_config.

These make NO real AWS calls and need NO credentials: the SSM client is
replaced with a botocore Stubber (or a fake that raises), so the whole file
runs as part of the default free `pytest tests/`. Anything that would hit
live AWS belongs behind RUN_LIVE_AWS_TESTS, not here.

What's covered:
  - precedence: env var > Parameter Store > coded default
  - the mechanical param-name <-> env-key mapping (both directions, round-trip)
  - graceful degradation when SSM raises AccessDeniedException (and no creds)
  - fetch-once caching: one GetParametersByPath no matter how many reads
  - USE_PARAM_STORE=off short-circuits SSM entirely
"""
import boto3
import pytest
from botocore.stub import Stubber

import aws_config


@pytest.fixture(autouse=True)
def _clean_config_state():
    """Every test starts (and leaves) with a cold cache and clean provenance,
    so import-time resolution and cross-test order can't leak in."""
    aws_config._reset_cache()
    yield
    aws_config._reset_cache()


def _stub_returning(params: dict[str, str]):
    """A stubbed SSM client whose one GetParametersByPath returns `params`
    (keyed by the FULL parameter name), as a single page."""
    client = boto3.client("ssm", region_name="us-east-1")
    stubber = Stubber(client)
    stubber.add_response(
        "get_parameters_by_path",
        {"Parameters": [{"Name": name, "Value": value} for name, value in params.items()]},
    )
    stubber.activate()
    return client, stubber


# --- mapping -------------------------------------------------------------
def test_param_name_to_env_key_is_mechanical():
    assert aws_config._param_key_to_env("/nns-chatbot/knowledge-base-id") == "KNOWLEDGE_BASE_ID"
    assert aws_config._param_key_to_env("/nns-chatbot/cognito-client-secret") == "COGNITO_CLIENT_SECRET"
    assert aws_config.env_to_param_name("KNOWLEDGE_BASE_ID") == "/nns-chatbot/knowledge-base-id"


def test_mapping_round_trips_for_every_documented_key():
    for env_key in (
        "KNOWLEDGE_BASE_ID",
        "DATA_SOURCE_ID",
        "DOCS_BUCKET",
        "GUARDRAIL_ID",
        "GATEWAY_URL",
        "COGNITO_DOMAIN",
        "COGNITO_CLIENT_ID",
        "COGNITO_CLIENT_SECRET",
        "UPLOAD_BUCKET",
        "MEMORY_TABLE",
    ):
        assert aws_config._param_key_to_env(aws_config.env_to_param_name(env_key)) == env_key


# --- precedence ----------------------------------------------------------
def test_env_var_beats_parameter_store(monkeypatch):
    """An explicitly set env var wins, and SSM isn't even consulted."""
    monkeypatch.setenv("USE_PARAM_STORE", "on")
    monkeypatch.setenv("KNOWLEDGE_BASE_ID", "kb-from-env")

    def _boom():
        raise AssertionError("SSM must not be consulted when the env var is set")

    monkeypatch.setattr(aws_config, "_ssm_client", _boom)

    assert aws_config.get_config("KNOWLEDGE_BASE_ID") == "kb-from-env"
    assert aws_config.config_provenance("KNOWLEDGE_BASE_ID") == "env"


def test_parameter_store_used_when_env_absent(monkeypatch):
    monkeypatch.setenv("USE_PARAM_STORE", "on")
    monkeypatch.delenv("KNOWLEDGE_BASE_ID", raising=False)
    client, stubber = _stub_returning({"/nns-chatbot/knowledge-base-id": "kb-from-ssm"})
    monkeypatch.setattr(aws_config, "_ssm_client", lambda: client)

    assert aws_config.get_config("KNOWLEDGE_BASE_ID") == "kb-from-ssm"
    assert aws_config.config_provenance("KNOWLEDGE_BASE_ID") == "ssm"
    assert aws_config.param_store_status() == "ok"
    stubber.assert_no_pending_responses()


def test_default_when_missing_everywhere(monkeypatch):
    monkeypatch.setenv("USE_PARAM_STORE", "on")
    monkeypatch.delenv("SOMETHING_ABSENT", raising=False)
    client, _ = _stub_returning({})  # Parameter Store has nothing for it
    monkeypatch.setattr(aws_config, "_ssm_client", lambda: client)

    assert aws_config.get_config("SOMETHING_ABSENT", "the-default") == "the-default"
    assert aws_config.config_provenance("SOMETHING_ABSENT") == "default"


# --- graceful degradation ------------------------------------------------
def test_access_denied_falls_back_without_raising(monkeypatch):
    monkeypatch.setenv("USE_PARAM_STORE", "on")
    monkeypatch.delenv("KNOWLEDGE_BASE_ID", raising=False)
    client = boto3.client("ssm", region_name="us-east-1")
    stubber = Stubber(client)
    stubber.add_client_error(
        "get_parameters_by_path", service_error_code="AccessDeniedException"
    )
    stubber.activate()
    monkeypatch.setattr(aws_config, "_ssm_client", lambda: client)

    # No exception: a denied Parameter Store degrades to env/default.
    assert aws_config.get_config("KNOWLEDGE_BASE_ID", "") == ""
    assert aws_config.param_store_status() == "access-denied"


def test_no_credentials_falls_back_without_raising(monkeypatch):
    from botocore.exceptions import NoCredentialsError

    monkeypatch.setenv("USE_PARAM_STORE", "on")
    monkeypatch.delenv("DOCS_BUCKET", raising=False)

    def _no_creds():
        raise NoCredentialsError()

    monkeypatch.setattr(aws_config, "_ssm_client", _no_creds)

    assert aws_config.get_config("DOCS_BUCKET", "") == ""
    assert aws_config.param_store_status() == "unreachable"


# --- caching -------------------------------------------------------------
def test_parameter_store_is_fetched_once(monkeypatch):
    """Many config reads, exactly one GetParametersByPath — the standard tier
    is throughput-limited, so per-request SSM calls are a bug."""
    monkeypatch.setenv("USE_PARAM_STORE", "on")
    monkeypatch.delenv("KNOWLEDGE_BASE_ID", raising=False)
    monkeypatch.delenv("DATA_SOURCE_ID", raising=False)

    calls = {"n": 0}
    client, stubber = _stub_returning(
        {
            "/nns-chatbot/knowledge-base-id": "kb-1",
            "/nns-chatbot/data-source-id": "ds-1",
        }
    )

    def _counting_factory():
        calls["n"] += 1
        return client

    monkeypatch.setattr(aws_config, "_ssm_client", _counting_factory)

    assert aws_config.get_config("KNOWLEDGE_BASE_ID") == "kb-1"
    assert aws_config.get_config("DATA_SOURCE_ID") == "ds-1"
    assert aws_config.get_config("KNOWLEDGE_BASE_ID") == "kb-1"  # third read
    assert calls["n"] == 1
    stubber.assert_no_pending_responses()


# --- kill switch ---------------------------------------------------------
def test_use_param_store_off_skips_ssm_entirely(monkeypatch):
    monkeypatch.setenv("USE_PARAM_STORE", "off")
    monkeypatch.delenv("KNOWLEDGE_BASE_ID", raising=False)

    def _boom():
        raise AssertionError("SSM must not be touched when USE_PARAM_STORE=off")

    monkeypatch.setattr(aws_config, "_ssm_client", _boom)

    assert aws_config.get_config("KNOWLEDGE_BASE_ID", "coded-default") == "coded-default"
    assert aws_config.config_provenance("KNOWLEDGE_BASE_ID") == "default"
    assert aws_config.param_store_status() == "disabled"
