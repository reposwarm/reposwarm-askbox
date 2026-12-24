"""On Bedrock a `us.` model ID becomes the same model's profile in AWS_REGION."""

import asyncio
import os

import pytest

os.environ["ARCH_HUB_URL"] = ""  # skip clone on startup

from src.adapters import claude_agent
from src.adapters.claude_agent import ClaudeAgentAdapter
from src.models import MODEL_TABLE, ModelNotAllowed, bedrock_model_for_region, resolve_request_model

SONNET, OPUS, HAIKU, FABLE, SONNET_46, OPUS_46 = (ids[1] for ids in MODEL_TABLE.values())

# region -> the prefix each table model gets there, in the order above
EXPECTED = {
    "us-east-1": "us us us us us us",
    "us-gov-west-1": "us us us us us us",
    "cn-north-1": "us us us us us us",
    "eu-isoe-west-1": "us us us us us us",
    "eusc-de-east-1": "us us us us us us",
    "": "us us us us us us",
    "ca-central-1": "us us us us us us",
    "ca-west-1": "ca us ca us us us",
    "eu-west-1": "eu eu eu global eu eu",
    "eu-west-2": "eu eu eu global eu eu",
    "eu-west-3": "eu eu eu global eu eu",
    "eu-central-1": "eu eu eu global eu eu",
    "eu-north-1": "eu eu eu global eu eu",
    "eu-central-2": "eu eu eu eu eu eu",
    "eu-south-1": "eu eu eu eu eu eu",
    "eu-south-2": "eu eu eu eu eu eu",
    "ap-northeast-1": "jp jp jp global jp global",
    "ap-northeast-3": "jp jp jp global jp global",
    "ap-southeast-2": "au au au global au au",
    "ap-southeast-4": "au au au global au au",
    "ap-southeast-6": "global global global global au au",
    "ap-south-1": "global global global global global global",
    "ap-south-2": "global global in global global global",
    "ap-southeast-1": "global global global global global global",
    "me-central-1": "global global global global global global",
    " EU-WEST-1 ": "eu eu eu global eu eu",
}


@pytest.mark.parametrize("region", EXPECTED)
def test_every_table_model_in_every_region(region):
    for us_id, prefix in zip((SONNET, OPUS, HAIKU, FABLE, SONNET_46, OPUS_46), EXPECTED[region].split()):
        assert bedrock_model_for_region(us_id, region) == us_id.replace("us.", f"{prefix}.", 1)


@pytest.mark.parametrize("model", [
    "global.anthropic.claude-sonnet-5-5", "eu.anthropic.claude-sonnet-5-5", "anthropic.claude-sonnet-5-5",
    "claude-sonnet-5-5", "sonnet", "my-model", "us.anthropic.claude-opus-4-1-20250805-v1:0",
    "arn:aws:bedrock:eu-west-1:123456789012:inference-profile/us.anthropic.claude-sonnet-5-5",
])
def test_any_other_value_is_kept(model):
    assert bedrock_model_for_region(model, "eu-west-1") == model


@pytest.fixture
def options(monkeypatch, tmp_path):
    def build(model, **env):
        for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_MODEL", "CLAUDE_CODE_USE_BEDROCK"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return ClaudeAgentAdapter(model).build_options(str(tmp_path), "sys")
    return build


def test_claude_agent_uses_the_profile_of_the_region(options):
    bedrock = {"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "eu-west-1"}
    assert options(SONNET, **bedrock).model == "eu.anthropic.claude-sonnet-5-5"
    assert options(SONNET, CLAUDE_CODE_USE_BEDROCK="1").model == SONNET
    # The agent CLI reads AWS_DEFAULT_REGION when AWS_REGION is unset or empty.
    for first in ({}, {"AWS_REGION": ""}):
        env = {"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_DEFAULT_REGION": "eu-west-1", **first}
        assert options(SONNET, **env).model == "eu.anthropic.claude-sonnet-5-5"
    assert options("claude-sonnet-5-5", AWS_REGION="eu-west-1").model == "claude-sonnet-5-5"


def test_claude_agent_maps_the_model_the_cli_reads_from_its_env(options):
    """With no model asked, the agent CLI takes ANTHROPIC_MODEL, which ask setup writes as a us. ID."""
    bedrock = {"CLAUDE_CODE_USE_BEDROCK": "1", "ANTHROPIC_MODEL": OPUS}
    assert options(None, AWS_REGION="eu-west-1", **bedrock).env["ANTHROPIC_MODEL"] == "eu.anthropic.claude-opus-5-5"
    assert "ANTHROPIC_MODEL" not in options(None, AWS_REGION="us-east-1", **bedrock).env
    assert "ANTHROPIC_MODEL" not in options(None, AWS_REGION="eu-west-1", ANTHROPIC_MODEL=OPUS).env


def test_failed_claude_agent_job_names_the_id_that_was_sent(monkeypatch, tmp_path):
    async def failing_query(prompt, options):
        raise RuntimeError("400")
        yield  # makes this an async generator, like the real query

    monkeypatch.setattr(claude_agent, "query", failing_query)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    adapter = ClaudeAgentAdapter(SONNET)
    with pytest.raises(RuntimeError):
        asyncio.run(adapter.ask("q", str(tmp_path), "sys"))
    assert adapter.model_used == "eu.anthropic.claude-sonnet-5-5"


def test_the_model_a_job_shows_can_be_asked_again(monkeypatch):
    for name in ("MODEL_ID", "ANTHROPIC_MODEL", "ASKBOX_ALLOWED_MODELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    assert resolve_request_model("eu.anthropic.claude-sonnet-5-5") == "eu.anthropic.claude-sonnet-5-5"
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK")
    with pytest.raises(ModelNotAllowed):
        resolve_request_model("eu.anthropic.claude-sonnet-5-5")
