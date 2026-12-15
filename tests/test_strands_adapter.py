"""Tests for the Strands adapter: default model and event-loop use."""

import asyncio
import os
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


def _fake_agent_class(delay: float, seen: dict):
    class FakeAgent:
        def __init__(self, model, **kwargs):
            seen["model_id"] = model.model_id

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
