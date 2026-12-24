"""Tests for the Strands adapter: default model and event-loop use."""

import asyncio
import os
import threading
import time
from unittest.mock import patch

import httpx
import pytest

os.environ["ARCH_HUB_URL"] = ""  # skip clone on startup

from src.adapters import strands_adapter
from src.adapters.strands_adapter import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_BEDROCK_MODEL,
    StrandsAdapter,
    resolve_model_id,
)

# Retired everywhere (Claude API and Bedrock); never a valid default.
RETIRED_MODELS = {
    "claude-sonnet-4-20250514",
    "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "claude-opus-4-20250514",
    "claude-3-7-sonnet-20250219",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
    "claude-3-haiku-20240307",
}


@pytest.mark.parametrize("use_bedrock", [True, False])
def test_default_is_current_model(monkeypatch, use_bedrock):
    monkeypatch.delenv("MODEL_ID", raising=False)
    model = resolve_model_id(None, use_bedrock)
    assert model not in RETIRED_MODELS
    assert "20250514" not in model and "claude-3" not in model
    assert model == (DEFAULT_BEDROCK_MODEL if use_bedrock else DEFAULT_ANTHROPIC_MODEL)


def test_defaults_are_sonnet_5_5():
    assert DEFAULT_ANTHROPIC_MODEL == "claude-sonnet-5-5"
    assert DEFAULT_BEDROCK_MODEL == "us.anthropic.claude-sonnet-5-5"


@pytest.mark.parametrize("use_bedrock", [True, False])
def test_model_id_env_wins(monkeypatch, use_bedrock):
    monkeypatch.setenv("MODEL_ID", "my-model")
    assert resolve_model_id(None, use_bedrock) == "my-model"


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_model_id_falls_back(monkeypatch, value):
    monkeypatch.setenv("MODEL_ID", value)
    assert resolve_model_id(None, True) == DEFAULT_BEDROCK_MODEL
    assert resolve_model_id("", False) == DEFAULT_ANTHROPIC_MODEL


def test_explicit_model_beats_env(monkeypatch):
    monkeypatch.setenv("MODEL_ID", "env-model")
    assert resolve_model_id("request-model", True) == "request-model"


class _FakeModel:
    def __init__(self, model_id, **kwargs):
        self.model_id = model_id
        self.region_name = kwargs.get("region_name")


def _fake_agent_class(delay: float, seen: dict):
    class FakeAgent:
        def __init__(self, model, **kwargs):
            seen["model_id"] = model.model_id
            seen["region_name"] = getattr(model, "region_name", None)

        def __call__(self, question):
            time.sleep(delay)  # a blocking agent run, like the real one
            return "answer"

    return FakeAgent


@pytest.mark.parametrize("bedrock", ["1", ""])
def test_ask_uses_default_model_when_unset(monkeypatch, tmp_path, bedrock):
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", bedrock)
    seen = {}
    with patch.object(strands_adapter, "Agent", _fake_agent_class(0, seen)), \
         patch.object(strands_adapter, "BedrockModel", _FakeModel), \
         patch.object(strands_adapter, "AnthropicModel", _FakeModel):
        answer = asyncio.run(StrandsAdapter().ask("q", str(tmp_path), "sys"))
    assert answer == "answer"
    assert seen["model_id"] == (DEFAULT_BEDROCK_MODEL if bedrock else DEFAULT_ANTHROPIC_MODEL)


@pytest.mark.parametrize("model, region, expected", [
    (None, "eu-west-1", "eu.anthropic.claude-sonnet-5-5"),
    ("us.anthropic.claude-opus-5-5", "ap-northeast-1", "jp.anthropic.claude-opus-5-5"),
    ("us.anthropic.claude-opus-5-5", "us-west-2", "us.anthropic.claude-opus-5-5"),
    # Unset or empty: AWS_DEFAULT_REGION, eu-west-1 in this test.
    ("us.anthropic.claude-opus-5-5", None, "eu.anthropic.claude-opus-5-5"),
    ("eu.anthropic.claude-opus-5-5", None, "eu.anthropic.claude-opus-5-5"),
    ("us.anthropic.claude-opus-5-5", "", "eu.anthropic.claude-opus-5-5"),
])
def test_ask_uses_the_profile_of_the_region(monkeypatch, tmp_path, model, region, expected):
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    if region is not None:
        monkeypatch.setenv("AWS_REGION", region)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    seen = {}
    adapter = StrandsAdapter(model)
    with patch.object(strands_adapter, "Agent", _fake_agent_class(0, seen)), \
         patch.object(strands_adapter, "BedrockModel", _FakeModel):
        asyncio.run(adapter.ask("q", str(tmp_path), "sys"))
    assert seen["model_id"] == adapter.model_used == expected
    assert seen["region_name"] == (region or "eu-west-1")


@pytest.mark.parametrize("aws_region, called", [
    (None, "us-east-1"),
    ("", ""),  # left to boto3, which reads the AWS config file
])
def test_region_when_the_environment_names_none(monkeypatch, tmp_path, aws_region, called):
    for name in ("MODEL_ID", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    if aws_region is not None:
        monkeypatch.setenv("AWS_REGION", aws_region)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    seen = {}
    with patch.object(strands_adapter, "Agent", _fake_agent_class(0, seen)), \
         patch.object(strands_adapter, "BedrockModel", _FakeModel):
        asyncio.run(StrandsAdapter().ask("q", str(tmp_path), "sys"))
    assert seen["model_id"] == DEFAULT_BEDROCK_MODEL
    assert seen["region_name"] == called


def test_health_answers_while_strands_job_runs(monkeypatch, tmp_path):
    """A slow blocking agent run must not stop the server answering /health."""
    from src import server

    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setattr(server, "ARCH_HUB_PATH", str(tmp_path))
    monkeypatch.setattr(server, "OUTPUT_DIR", str(tmp_path / "out"))
    seen = {}

    async def scenario():
        job = server.AskJob(id="slow1", question="q", status=server.AskStatus.queued,
                            adapter="strands", created_at=time.time())
        server.jobs[job.id] = job
        task = asyncio.create_task(server._run_job(job))
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for _ in range(100):  # wait until the job is running
                if job.status == server.AskStatus.running and "model_id" in seen:
                    break
                await asyncio.sleep(0.01)
            start = time.monotonic()
            resp = await asyncio.wait_for(client.get("/health"), timeout=2)
            elapsed = time.monotonic() - start
        running = resp.json()["jobs_running"]
        await task
        return resp.status_code, running, elapsed, job

    try:
        with patch.object(strands_adapter, "Agent", _fake_agent_class(3, seen)), \
             patch.object(strands_adapter, "BedrockModel", _FakeModel):
            status, running, elapsed, job = asyncio.run(scenario())
    finally:
        server.jobs.pop("slow1", None)

    assert status == 200
    assert running == 1
    assert elapsed < 1
    assert job.status == server.AskStatus.completed
    assert job.answer == "answer"


def _strands_job(server, job_id: str, question: str):
    job = server.AskJob(id=job_id, question=question, status=server.AskStatus.queued,
                        adapter="strands", created_at=time.time())
    server.jobs[job.id] = job
    return job


def test_strands_job_counts_its_tool_calls(monkeypatch, tmp_path):
    """Each tool the Strands agent calls is counted on the job, as for the Claude adapter."""
    from src import server

    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setattr(server, "ARCH_HUB_PATH", str(tmp_path))
    monkeypatch.setattr(server, "OUTPUT_DIR", str(tmp_path / "out"))

    class FakeAgent:
        def __init__(self, model, **kwargs):
            pass

        def __call__(self, question):
            strands_adapter.list_repos()
            strands_adapter.search_arch(query="billing")
            return "answer"

    job = _strands_job(server, "count1", "q")
    try:
        with patch.object(strands_adapter, "Agent", FakeAgent), \
             patch.object(strands_adapter, "BedrockModel", _FakeModel):
            asyncio.run(server._run_job(job))
    finally:
        server.jobs.pop("count1", None)

    assert job.status == server.AskStatus.completed
    assert job.tool_calls == 2


def test_late_tool_call_of_a_timed_out_run_stays_on_its_own_job(monkeypatch, tmp_path):
    """A Strands run that timed out keeps working in its thread. A tool it
    calls later must not be counted on the job that runs next."""
    from src import server

    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setattr(server, "ARCH_HUB_PATH", str(tmp_path))
    monkeypatch.setattr(server, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(server, "JOB_TIMEOUT_SECONDS", 0.2)
    go_on = threading.Event()

    class FakeAgent:
        def __init__(self, model, **kwargs):
            pass

        def __call__(self, question):
            if question == "slow":
                go_on.wait(timeout=5)  # still here when the job times out
            strands_adapter.list_repos()
            return "answer"

    slow = _strands_job(server, "late1", "slow")
    fast = _strands_job(server, "late2", "fast")

    async def scenario():
        await server._run_job(slow)  # times out; its thread is still waiting
        await server._run_job(fast)
        go_on.set()  # now the old thread makes its tool call
        for _ in range(200):
            if slow.tool_calls:
                break
            await asyncio.sleep(0.01)

    try:
        with patch.object(strands_adapter, "Agent", FakeAgent), \
             patch.object(strands_adapter, "BedrockModel", _FakeModel):
            asyncio.run(scenario())
    finally:
        go_on.set()
        server.jobs.pop("late1", None)
        server.jobs.pop("late2", None)

    assert slow.status == server.AskStatus.failed
    assert fast.status == server.AskStatus.completed
    assert fast.tool_calls == 1
    assert slow.tool_calls == 1


def test_status_callback_that_reports_a_tool_call_comes_back():
    """The job's callback may itself report a tool call. That must not wait
    for ever on the lock its own thread already holds."""
    seen = []

    def on_status(msg):
        seen.append(msg)
        if msg == "Tool: outer":
            strands_adapter._report_tool_call("inner")

    def run():
        strands_adapter._on_status.set(on_status)
        strands_adapter._report_tool_call("outer")

    # A daemon thread: a hang fails this test and does not hold the suite.
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=2)

    assert not thread.is_alive(), "the report never came back"
    assert seen == ["Tool: outer", "Tool: inner"]
