"""ASK-5: bugs from the 2026-12-15 AWS end-to-end runs.

N5: OUTPUT_DIR defaulted to /output, so on a plain host every job failed with
    Permission denied after the model work was done.
12: a job never said which model answered (`model` was missing, read as null).
10: ask-cli's help names `--adapter claude-agent`, which askbox refused (422).
"""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
from fastapi.testclient import TestClient

os.environ["ARCH_HUB_URL"] = ""  # skip clone on startup

from src import agent, server  # noqa: E402
from src.adapters import claude_agent, strands_adapter  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


@pytest.fixture
def srv(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    hub.mkdir()
    (hub / "a.arch.md").write_text("# a\n")
    monkeypatch.setattr(server, "ARCH_HUB_URL", "")
    monkeypatch.setattr(server, "ARCH_HUB_PATH", str(hub))
    monkeypatch.setattr(server, "OUTPUT_DIR", str(tmp_path / "out"))
    for name in ("ASKBOX_ALLOWED_MODELS", "MODEL_ID", "ANTHROPIC_MODEL", "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server, "DEFAULT_MODEL", None)
    monkeypatch.setattr(server, "arch_hub_ready", True)
    monkeypatch.setattr(server, "question_lock", asyncio.Lock())
    monkeypatch.setattr(server, "jobs", {})
    return server


# --- N5: output dir ----------------------------------------------------------

def _import_output_dir(env: dict) -> str:
    """OUTPUT_DIR as a fresh `import src.server` sees it, with only `env` set."""
    out = subprocess.run(
        [sys.executable, "-c", "import src.server as s; print(s.OUTPUT_DIR)"],
        cwd=REPO, env=env, capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def _base_env(home: Path) -> dict:
    return {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "ARCH_HUB_URL": ""}


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_or_blank_output_dir_defaults_under_home(tmp_path, value):
    env = _base_env(tmp_path)
    if value is not None:
        env["OUTPUT_DIR"] = value
    assert _import_output_dir(env) == str(tmp_path / ".askbox" / "output")


def test_explicit_output_dir_is_kept(tmp_path):
    env = _base_env(tmp_path) | {"OUTPUT_DIR": "/output"}
    assert _import_output_dir(env) == "/output"


def test_check_makes_a_relative_path_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = agent.check_output_dir("answers/x")
    assert out == tmp_path / "answers" / "x" and out.is_dir()


def test_check_accepts_a_path_with_spaces_and_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    out = agent.check_output_dir("~/my answers")
    assert out == tmp_path / "my answers" and out.is_dir()
    assert list(out.iterdir()) == []  # the write check leaves nothing behind


def test_check_refuses_a_path_under_a_file(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(agent.OutputDirError) as e:
        agent.check_output_dir(str(tmp_path / "file" / "out"))
    assert str(tmp_path / "file" / "out") in str(e.value)
    assert "OUTPUT_DIR" in str(e.value)


@pytest.mark.skipif(IS_ROOT, reason="root can write a read-only directory")
def test_check_refuses_a_read_only_dir(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        with pytest.raises(agent.OutputDirError, match="not writable"):
            agent.check_output_dir(str(ro))
    finally:
        ro.chmod(0o700)


def test_server_will_not_start_with_an_unwritable_output_dir(srv, tmp_path, monkeypatch):
    (tmp_path / "file").write_text("x")
    monkeypatch.setattr(srv, "OUTPUT_DIR", str(tmp_path / "file" / "out"))
    with pytest.raises(agent.OutputDirError):
        with TestClient(srv.app):
            pass


def test_server_start_makes_output_dir_absolute(srv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(srv, "OUTPUT_DIR", "rel out")
    with TestClient(srv.app) as client:
        assert client.get("/health").status_code == 200
    assert srv.OUTPUT_DIR == str(tmp_path / "rel out")


def test_failed_save_keeps_the_answer(srv, tmp_path, monkeypatch):
    """The answer is already paid for; a full or broken disk must not lose it."""
    (tmp_path / "file").write_text("x")
    monkeypatch.setattr(srv, "OUTPUT_DIR", str(tmp_path / "file" / "out"))

    class Fake:
        model_used = None

        async def ask(self, **kw):
            return "the answer"

    monkeypatch.setattr(srv, "get_adapter", lambda name, model: Fake())
    job = srv.AskJob(id="j1", question="q", status=srv.AskStatus.queued,
                     adapter="strands", created_at=time.time())
    asyncio.run(srv._run_job(job))
    assert job.status == srv.AskStatus.completed
    assert job.answer == "the answer"


def test_cli_reads_output_dir_and_hub_path_from_env(tmp_path, monkeypatch):
    """`--output-dir` and `--arch-hub-path` had argparse defaults, so the env vars were never read."""
    seen = {}

    async def fake_run_question(**kw):
        seen.update(kw)
        return "a"

    monkeypatch.setattr(agent, "run_question", fake_run_question)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "o"))
    monkeypatch.setenv("ARCH_HUB_PATH", str(tmp_path / "h"))
    monkeypatch.setenv("ASKBOX_ADAPTER", "strands")
    monkeypatch.setattr(sys, "argv", ["askbox", "-q", "q", "--arch-hub-url", "https://github.com/a/b.git"])
    agent.main()
    assert seen["output_dir"] == str(tmp_path / "o")
    assert seen["arch_hub_path"] == str(tmp_path / "h")
    assert seen["adapter_name"] == "strands"


# --- 12: the job says which model answered -----------------------------------

class _FakeModel:
    def __init__(self, model_id, **kwargs):
        self.model_id = model_id


class _FakeStrandsAgent:
    def __init__(self, model, **kwargs):
        pass

    def __call__(self, question):
        return "answer"


def _ask_and_wait(srv, body: dict) -> dict:
    async def scenario():
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/ask", json=body)
            assert resp.status_code == 200, resp.text
            job_id = resp.json()["id"]
            for _ in range(200):
                job = (await client.get(f"/ask/{job_id}")).json()
                if job["status"] in ("completed", "failed"):
                    listed = (await client.get("/ask")).json()
                    assert listed[0]["model"] == job["model"]
                    return job
                await asyncio.sleep(0.01)
        raise AssertionError("job did not finish")
    return asyncio.run(scenario())


@pytest.mark.parametrize("body_model, expected", [
    (None, "us.anthropic.claude-sonnet-5-5"),   # nothing asked: the real default
    ("", "us.anthropic.claude-sonnet-5-5"),     # empty string counts as unset
    ("haiku", "us.anthropic.claude-haiku-5-5"),  # alias: the full ID that ran
    ("us.anthropic.claude-opus-5-5", "us.anthropic.claude-opus-5-5"),
])
def test_strands_job_reports_the_model_used(srv, monkeypatch, body_model, expected):
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    body = {"question": "q", "adapter": "strands"}
    if body_model is not None:
        body["model"] = body_model
    with patch.object(strands_adapter, "Agent", _FakeStrandsAgent), \
         patch.object(strands_adapter, "BedrockModel", _FakeModel):
        job = _ask_and_wait(srv, body)
    assert job["status"] == "completed", job
    assert job["model"] == expected


def test_strands_job_reports_model_id_env_default(srv, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("MODEL_ID", "us.anthropic.claude-haiku-5-5")
    monkeypatch.setattr(srv, "DEFAULT_MODEL", "us.anthropic.claude-haiku-5-5")
    with patch.object(strands_adapter, "Agent", _FakeStrandsAgent), \
         patch.object(strands_adapter, "BedrockModel", _FakeModel):
        job = _ask_and_wait(srv, {"question": "q", "adapter": "strands"})
    assert job["model"] == "us.anthropic.claude-haiku-5-5"


def _fake_query(model_from_cli: str):
    async def query(prompt, options):
        yield AssistantMessage(content=[TextBlock(text="hi")], model=model_from_cli)
        yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                            is_error=False, num_turns=1, session_id="s", result="answer")
    return query


# What the CLI reports on Bedrock (seen live): the plain name, not the profile ID.
@pytest.mark.parametrize("body_model, cli_model, expected", [
    (None, "claude-opus-5-5", "claude-opus-5-5"),  # nothing set: the CLI's own default
    ("", "claude-opus-5-5", "claude-opus-5-5"),
    ("haiku", "claude-haiku-5-5", "us.anthropic.claude-haiku-5-5"),  # set: the ID that was sent
])
def test_claude_agent_job_reports_the_model_used(srv, monkeypatch, body_model, cli_model, expected):
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    body = {"question": "q"}
    if body_model is not None:
        body["model"] = body_model
    with patch.object(claude_agent, "query", _fake_query(cli_model)):
        job = _ask_and_wait(srv, body)
    assert job["status"] == "completed", job
    assert job["model"] == expected


def test_queued_job_shows_the_asked_model(srv, monkeypatch):
    async def no_run(job, model=None):
        return None
    monkeypatch.setattr(srv, "_run_job", no_run)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    client = TestClient(srv.app)
    job_id = client.post("/ask", json={"question": "q", "model": "haiku"}).json()["id"]
    assert client.get(f"/ask/{job_id}").json()["model"] == "us.anthropic.claude-haiku-5-5"


# --- 10: the adapter name ask-cli's help shows --------------------------------

def test_claude_agent_is_accepted_as_claude_agent_sdk(srv, monkeypatch):
    async def no_run(job, model=None):
        return None
    monkeypatch.setattr(srv, "_run_job", no_run)
    client = TestClient(srv.app)
    resp = client.post("/ask", json={"question": "q", "adapter": "claude-agent"})
    assert resp.status_code == 200
    assert client.get(f"/ask/{resp.json()['id']}").json()["adapter"] == "claude-agent-sdk"
