"""
Every per-deployment AWS identifier the agents need, in one place.

Config resolves from three sources, in this order of precedence:

    1. an explicitly set environment variable (real shell env or `.env`)
    2. AWS Systems Manager Parameter Store (path prefix `/nns-chatbot/`)
    3. the coded default

So a clone of this repo picks up *your* deployment's IDs rather than
someone else's, and the same code runs unchanged against commercial AWS or
GovCloud (Parameter Store exists in both partitions). An env var always
wins, so local/offline dev and one-off overrides keep working with zero
setup, and an existing `.env` clone keeps working exactly as before —
Parameter Store is an *additional* source, not a replacement.

The setup scripts and the CDK stack write the IDs into Parameter Store as
they create the resources, so after a teardown/rebuild there is normally
nothing to paste anywhere: `python agents/env_check.py` confirms it.

Reads are lenient here (missing ones are None/""). Nothing blows up at
import time; if Parameter Store is unreachable or access is denied, we log
one warning and fall back to env/.env. env_check.py is what fails fast,
with a readable error, when a required value is missing from *all* sources.
"""
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# --- .env loading -------------------------------------------------------
# Deliberately hand-rolled rather than pulling in python-dotenv: it is ~15
# lines, and it keeps the dependency list short enough to audit by eye,
# which matters more than usual for a repo destined for an air-gapped
# GovCloud account.
def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        # A blank line in .env means "I have no value for this", so it must
        # not be exported. Otherwise `BEDROCK_MODEL_ID=` sets the variable
        # to "", and every `os.environ.get(name, sensible_default)` in the
        # codebase silently resolves to "" instead of the default.
        if not value:
            continue
        # Real environment wins, so `KNOWLEDGE_BASE_ID=x streamlit run ...`
        # still overrides the file for a one-off.
        os.environ.setdefault(key, value)


_load_dotenv()

# --- Region and partition ------------------------------------------------
# No default region: guessing one is how a "why is my KB empty?" hour
# starts. env_check.py turns a missing value into a readable error.
#
# REGION and AWS_PROFILE deliberately do NOT go through Parameter Store —
# they are what lets us *reach* Parameter Store in the first place, so they
# have to come from the local environment.
REGION = os.environ.get("AWS_REGION", "")

# GovCloud lives in the `aws-us-gov` IAM partition, so every ARN this code
# builds has to be constructed from this rather than the literal "aws".
IS_GOVCLOUD = REGION.startswith("us-gov")
PARTITION = "aws-us-gov" if IS_GOVCLOUD else "aws"


# --- Parameter Store -----------------------------------------------------
# Setup scripts / the CDK stack write each resource ID under this prefix;
# we read them all in one paginated call at first access and cache the
# result. Standard-tier parameters are free but throughput-limited, so we
# never call SSM per request.
#
# Override the prefix with PARAM_STORE_PREFIX; disable the whole mechanism
# (falling back to pure env/.env, i.e. exactly the old behavior) with
# USE_PARAM_STORE=off.
PARAM_STORE_PREFIX = os.environ.get("PARAM_STORE_PREFIX", "/nns-chatbot/")
if not PARAM_STORE_PREFIX.endswith("/"):
    PARAM_STORE_PREFIX += "/"

# Set by _load_from_param_store(); read by env_check.py to tell "SSM
# unreachable / access denied" apart from "parameter simply not there".
#   None -> not fetched yet   "disabled" -> USE_PARAM_STORE=off
#   "no-region" -> AWS_REGION unset, nothing to query
#   "ok" -> fetched (params may still be empty)
#   "access-denied" -> lacked ssm:GetParametersByPath and/or kms:Decrypt
#   "unreachable" -> no credentials / endpoint error / other client error
_param_store_status: str | None = None

# env-key -> value, fetched once and cached at module level. None until the
# first access; {} is a legitimate fetched-but-empty result.
_param_cache: dict[str, str] | None = None

# env-key -> "env" | "ssm" | "default", filled by get_config so env_check
# can report where each value actually resolved from.
_provenance: dict[str, str] = {}


def _param_store_enabled() -> bool:
    return os.environ.get("USE_PARAM_STORE", "on").strip().lower() not in (
        "off",
        "0",
        "false",
        "no",
    )


def _param_key_to_env(name: str) -> str:
    """`/nns-chatbot/knowledge-base-id` -> `KNOWLEDGE_BASE_ID`.

    Mechanical (strip prefix, `-` -> `_`, uppercase) so param names and env
    keys never drift out of a hand-maintained mapping.
    """
    return name[len(PARAM_STORE_PREFIX):].replace("-", "_").upper()


def env_to_param_name(env_key: str) -> str:
    """`KNOWLEDGE_BASE_ID` -> `/nns-chatbot/knowledge-base-id`.

    The inverse of _param_key_to_env, used by the scripts that WRITE
    parameters so they don't hardcode the string form either.
    """
    return PARAM_STORE_PREFIX + env_key.lower().replace("_", "-")


def _ssm_client():
    """Isolated so tests can monkeypatch it with a stubbed client."""
    import boto3

    return boto3.client("ssm", region_name=REGION or None)


def _load_from_param_store() -> dict[str, str]:
    """One paginated GetParametersByPath, keyed by env-key. Returns {} (and
    sets _param_store_status) on any failure, after a single warning — a
    missing/denied Parameter Store must never take the app down, only
    env_check does that."""
    global _param_store_status

    if not _param_store_enabled():
        _param_store_status = "disabled"
        return {}
    if not REGION:
        # Without a region there is nothing to query and boto3 would raise
        # NoRegionError. env_check reports the missing region separately.
        _param_store_status = "no-region"
        return {}

    # Imported lazily and locally so importing aws_config never hard-depends
    # on botocore being importable (keeps the offline story simple).
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        EndpointConnectionError,
        NoCredentialsError,
    )

    try:
        client = _ssm_client()
        params: dict[str, str] = {}
        paginator = client.get_paginator("get_parameters_by_path")
        for page in paginator.paginate(
            Path=PARAM_STORE_PREFIX, Recursive=True, WithDecryption=True
        ):
            for p in page.get("Parameters", []):
                params[_param_key_to_env(p["Name"])] = p["Value"]
        _param_store_status = "ok"
        return params
    except NoCredentialsError:
        _param_store_status = "unreachable"
        logger.warning(
            "Parameter Store: no AWS credentials — falling back to env/.env "
            "for config (%s*).",
            PARAM_STORE_PREFIX,
        )
        return {}
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code in ("AccessDeniedException", "AccessDenied"):
            _param_store_status = "access-denied"
            logger.warning(
                "Parameter Store: access denied (need ssm:GetParametersByPath, "
                "and kms:Decrypt for the client secret) — falling back to "
                "env/.env for config (%s*).",
                PARAM_STORE_PREFIX,
            )
        else:
            _param_store_status = "unreachable"
            logger.warning(
                "Parameter Store: %s — falling back to env/.env for config (%s*).",
                code or error,
                PARAM_STORE_PREFIX,
            )
        return {}
    except (EndpointConnectionError, BotoCoreError) as error:
        _param_store_status = "unreachable"
        logger.warning(
            "Parameter Store: %s — falling back to env/.env for config (%s*).",
            str(error).split(chr(10))[0],
            PARAM_STORE_PREFIX,
        )
        return {}


def _params() -> dict[str, str]:
    """The fetched-once, cached parameter dict."""
    global _param_cache
    if _param_cache is None:
        _param_cache = _load_from_param_store()
    return _param_cache


def get_config(key: str, default: str | None = None):
    """Resolve one config value with precedence env > Parameter Store >
    default, recording where it came from for env_check.

    `key` is the env-style name (e.g. "KNOWLEDGE_BASE_ID"). An empty string
    is treated as "not set", matching how the rest of the codebase reads
    config, so a blank env var falls through to Parameter Store rather than
    masking it.
    """
    value = os.environ.get(key)
    if value:
        _provenance[key] = "env"
        return value

    params = _params()
    ssm_value = params.get(key)
    if ssm_value:
        _provenance[key] = "ssm"
        return ssm_value

    _provenance[key] = "default"
    return default


def config_provenance(key: str) -> str:
    """Where get_config(key) resolved from: 'env', 'ssm', or 'default'.
    'default' when the key hasn't been resolved yet."""
    return _provenance.get(key, "default")


def param_store_status() -> str:
    """Fetch (if needed) and report Parameter Store reachability so
    env_check can distinguish unreachable/denied from simply-not-present."""
    _params()
    return _param_store_status or "ok"


def _reset_cache() -> None:
    """Drop the cached parameter fetch and provenance. For tests only."""
    global _param_cache, _param_store_status
    _param_cache = None
    _param_store_status = None
    _provenance.clear()


# --- Resource identifiers ------------------------------------------------
# Each resolves env > Parameter Store > default via get_config. Consumers
# keep importing these names unchanged, so nothing downstream had to move.

# From the `cdk deploy` outputs (the CDK stack writes them to SSM).
KNOWLEDGE_BASE_ID = get_config("KNOWLEDGE_BASE_ID", "")
DATA_SOURCE_ID = get_config("DATA_SOURCE_ID", "")
DOCS_BUCKET = get_config("DOCS_BUCKET", "")
GUARDRAIL_ID = get_config("GUARDRAIL_ID", "")
# DRAFT always reflects the latest deployed stack config, so guardrail
# edits take effect on the next `cdk deploy` with no version bookkeeping.
# Not written to SSM — DRAFT is the same everywhere.
GUARDRAIL_VERSION = get_config("GUARDRAIL_VERSION", "DRAFT")

# From setup_gateway.py (it writes them to SSM).
GATEWAY_URL = get_config("GATEWAY_URL", "")
COGNITO_DOMAIN = get_config("COGNITO_DOMAIN", "")
COGNITO_CLIENT_ID = get_config("COGNITO_CLIENT_ID", "")

# The DynamoDB table create_memory.py makes (AgentCore Memory isn't
# available in GovCloud, so memory lives in DynamoDB). Fixed name, no
# random suffix — the default already matches.
MEMORY_TABLE = get_config("MEMORY_TABLE", "NnsChatbotMemory")

# --- Multimodal upload pipeline -----------------------------------------
# Staging bucket for user uploads and Bedrock Data Automation output. Kept
# separate from DOCS_BUCKET so a failed extraction never leaves a partial
# artifact sitting in the Knowledge Base's data source. Written to SSM by
# setup_upload_bucket.py (outside CDK, because the bucket survives teardown).
UPLOAD_BUCKET = get_config("UPLOAD_BUCKET", "")

# BDA's built-in project handles all four modalities with no setup. Set
# BDA_PROJECT_ARN to point at your own project if you add blueprints.
BDA_PROJECT_ARN = get_config("BDA_PROJECT_ARN", "")

# BDA requires an inference profile ARN. The prefix is partition-specific
# in exactly the way the Bedrock model IDs are ("us." commercial vs
# "us-gov." in GovCloud), so it is derived rather than hardcoded.
BDA_PROFILE_ARN = get_config("BDA_PROFILE_ARN", "")


def bda_project_arn(account_id: str) -> str:
    """AWS-managed default BDA project — no project creation needed."""
    return BDA_PROJECT_ARN or (
        f"arn:{PARTITION}:bedrock:{REGION}:aws:data-automation-project/public-default"
    )


def bda_profile_arn(account_id: str) -> str:
    """Inference profile BDA runs under, in the caller's own account."""
    if BDA_PROFILE_ARN:
        return BDA_PROFILE_ARN
    prefix = "us-gov" if IS_GOVCLOUD else "us"
    return (
        f"arn:{PARTITION}:bedrock:{REGION}:{account_id}"
        f":data-automation-profile/{prefix}.data-automation-v1"
    )
