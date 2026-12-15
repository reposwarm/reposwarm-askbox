"""Server hardening: refresh cannot pick the hub or leak the token, request
input is validated early, and jobs are capped, expire and have a deadline."""

import asyncio
import os
import subprocess
import time

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ["ARCH_HUB_URL"] = ""  # skip clone on startup

from src import agent, arch_hub, server  # noqa: E402

TOKEN = "FAKE_TOKEN_abc123"
HUB = "https://github.com/acme/hub.git"


@pytest.fixture
def srv(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.setattr(server, "ARCH_HUB_URL", HUB)
    monkeypatch.setattr(server, "ARCH_HUB_BRANCH", "main")
    monkeypatch.setattr(server, "ARCH_HUB_PATH", str(tmp_path / "hub"))
    monkeypatch.setattr(server, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(server, "ALLOWED_HUB_URLS", set(), raising=False)
    monkeypatch.setattr(server, "ALLOWED_HUB_BRANCHES", set(), raising=False)
    monkeypatch.setattr(server, "ALLOWED_MODELS", set(), raising=False)
    monkeypatch.setattr(server, "DEFAULT_MODEL", None)
    monkeypatch.setattr(server, "arch_hub_ready", True)
    monkeypatch.setattr(server, "question_lock", asyncio.Lock())
    monkeypatch.setattr(server, "jobs", {})
    return server


@pytest.fixture
def git_calls(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(arch_hub.subprocess, "run", run)
    return calls


def test_refresh_failure_body_has_no_token(srv, monkeypatch):
    """askbox-1: on main the 500 body held the clone argv with the token."""
    def run(cmd, **kw):
        raise subprocess.CalledProcessError(128, cmd, stderr="fatal: repository not found")
    monkeypatch.setattr(arch_hub.subprocess, "run", run)
    resp = TestClient(srv.app).post("/arch-hub/refresh")
    assert resp.status_code == 500
    assert TOKEN not in resp.text
    assert "x-access-token" not in resp.text
    assert "repository not found" in resp.text


@pytest.mark.parametrize("params", [
    {"url": "https://evil.example/hub.git"},
    {"url": "https://evil.example/github.com/hub.git"},
    {"url": "file:///etc"},
    {"url": "--upload-pack=touch /tmp/pwned"},
    {"branch": "attacker-branch"},
    {"branch": "--upload-pack=x"},
])
def test_refresh_refuses_url_or_branch_not_on_the_allowlist(srv, git_calls, params):
    """askbox-m2/-2: a caller cannot choose where the server clones from."""
    resp = TestClient(srv.app).post("/arch-hub/refresh", params=params)
    assert resp.status_code == 400
    assert git_calls == []
    assert srv.ARCH_HUB_URL == HUB and srv.ARCH_HUB_BRANCH == "main"


def test_refresh_accepts_allowlisted_url_and_branch(srv, git_calls, monkeypatch):
    other = "https://github.com/acme/hub2.git"
    monkeypatch.setattr(srv, "ALLOWED_HUB_URLS", {other})
    monkeypatch.setattr(srv, "ALLOWED_HUB_BRANCHES", {"dev"})
    resp = TestClient(srv.app).post("/arch-hub/refresh", params={"url": other, "branch": "dev"})
    assert resp.status_code == 200
    assert git_calls[0][git_calls[0].index("--") + 1] == other
    assert srv.ARCH_HUB_URL == other and srv.ARCH_HUB_BRANCH == "dev"


def test_allowlisted_but_bad_url_is_still_refused_by_validation(srv, git_calls, monkeypatch):
    bad = "http://github.com/acme/hub.git"
    monkeypatch.setattr(srv, "ALLOWED_HUB_URLS", {bad})
    resp = TestClient(srv.app).post("/arch-hub/refresh", params={"url": bad})
    assert resp.status_code == 500
    assert git_calls == []
    assert srv.ARCH_HUB_URL == HUB


def test_refresh_updates_existing_clone_and_reports_real_count(srv, git_calls, tmp_path):
    """askbox-7: refresh of an existing clone fetches the configured URL; n7: count = loader."""
    hub = tmp_path / "hub"
    (hub / ".git").mkdir(parents=True)
    (hub / "a.arch.md").write_text("# a")
    (hub / "nested").mkdir()
    (hub / "nested" / "b.arch.md").write_text("# b")
    resp = TestClient(srv.app).post("/arch-hub/refresh")
    assert resp.status_code == 200
    assert resp.json()["repos"] == 1
    assert any("fetch" in c for c in git_calls)
    loaded = arch_hub.ArchHub(str(hub))
    loaded.load()
    assert len(loaded.repos) == 1


def test_refresh_waits_for_a_running_question(srv, git_calls):
    """n2: a refresh must not change the hub while a question reads it."""
    async def scenario():
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await srv.question_lock.acquire()
            task = asyncio.create_task(client.post("/arch-hub/refresh"))
            await asyncio.sleep(0.2)
            during = list(git_calls)
            srv.question_lock.release()
            resp = await asyncio.wait_for(task, 5)
        return during, resp

    during, resp = asyncio.run(scenario())
    assert during == []
    assert resp.status_code == 200 and git_calls


def test_unknown_adapter_is_rejected_at_once(srv):
    """askbox-16"""
    resp = TestClient(srv.app).post("/ask", json={"question": "q", "adapter": "nope"})
    assert resp.status_code == 422
    assert srv.jobs == {}


def _no_run(monkeypatch):
    async def fake(job, model=None):
        return None
    monkeypatch.setattr(server, "_run_job", fake)


def test_caller_cannot_pick_an_unlisted_model(srv, monkeypatch):
    """askbox-10: any caller could choose any (costly) model."""
    _no_run(monkeypatch)
    client = TestClient(srv.app)
    assert client.post("/ask", json={"question": "q", "model": "claude-opus-5-5"}).status_code == 400
    monkeypatch.setattr(srv, "ALLOWED_MODELS", {"claude-opus-5-5"})
    assert client.post("/ask", json={"question": "q", "model": "claude-opus-5-5"}).status_code == 200
    assert client.post("/ask", json={"question": "q", "model": "  "}).status_code == 200


def test_pending_jobs_are_capped(srv, monkeypatch):
    """askbox-10: the job store and queue grew without bound."""
    _no_run(monkeypatch)
    monkeypatch.setattr(srv, "MAX_PENDING_JOBS", 3, raising=False)
    client = TestClient(srv.app)
    codes = [client.post("/ask", json={"question": "q"}).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert len(srv.jobs) == 3


def test_finished_jobs_expire_and_are_capped(srv, monkeypatch):
    monkeypatch.setattr(srv, "JOB_TTL_SECONDS", 60, raising=False)
    monkeypatch.setattr(srv, "MAX_STORED_JOBS", 3, raising=False)
    now = time.time()

    def job(i, status, age):
        srv.jobs[f"j{i}"] = srv.AskJob(id=f"j{i}", question="q", status=status, adapter="strands",
                                       created_at=now - age, completed_at=now - age)

    job(0, srv.AskStatus.completed, 120)  # past TTL
    job(1, srv.AskStatus.failed, 50)
    job(2, srv.AskStatus.completed, 40)
    job(3, srv.AskStatus.completed, 30)
    job(4, srv.AskStatus.completed, 20)
    job(5, srv.AskStatus.running, 500)  # never dropped while running
    resp = TestClient(srv.app).get("/ask", params={"limit": 100})
    assert sorted(j["id"] for j in resp.json()) == ["j3", "j4", "j5"]


def test_hung_question_times_out_and_frees_the_queue(srv, monkeypatch):
    """n6: a hung model call held the question lock forever."""
    monkeypatch.setattr(srv, "JOB_TIMEOUT_SECONDS", 0.2, raising=False)

    class Hung:
        async def ask(self, **kw):
            await asyncio.sleep(3600)

    monkeypatch.setattr(srv, "get_adapter", lambda name, model: Hung())

    async def scenario():
        job = srv.AskJob(id="hung", question="q", status=srv.AskStatus.queued,
                         adapter="strands", created_at=time.time())
        await asyncio.wait_for(srv._run_job(job), 5)
        return job, srv.question_lock.locked()

    job, locked = asyncio.run(scenario())
    assert job.status == srv.AskStatus.failed
    assert "Timed out" in job.error
    assert job.completed_at is not None
    assert not locked


@pytest.mark.parametrize("blank", ["", "   ", " \t"])
def test_blank_model_is_unset_for_both_adapters(blank):
    """n5: the Claude Agent SDK adapter passed a blank MODEL_ID through."""
    claude = agent.get_adapter("claude-agent-sdk", blank)
    assert claude.model is None
    assert claude.build_options("/hub", "sys").model is None
    assert agent.get_adapter("strands", blank).model_id is None


def test_strands_models_get_a_read_timeout(monkeypatch, tmp_path):
    """n6: client read timeouts on the model call."""
    from src.adapters import strands_adapter
    seen = {}

    class FakeModel:
        def __init__(self, model_id, **kw):
            seen.update(kw)
            self.model_id = model_id

    class FakeAgent:
        def __init__(self, **kw):
            pass

        def __call__(self, q):
            return "ok"

    monkeypatch.setattr(strands_adapter, "Agent", FakeAgent)
    monkeypatch.setattr(strands_adapter, "BedrockModel", FakeModel)
    monkeypatch.setattr(strands_adapter, "AnthropicModel", FakeModel)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    asyncio.run(strands_adapter.StrandsAdapter().ask("q", str(tmp_path), "s"))
    assert seen["boto_client_config"].read_timeout == strands_adapter.MODEL_READ_TIMEOUT_SECONDS
    seen.clear()
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "")
    asyncio.run(strands_adapter.StrandsAdapter().ask("q", str(tmp_path), "s"))
    assert seen["client_args"]["timeout"] == strands_adapter.MODEL_READ_TIMEOUT_SECONDS


def test_startup_never_logs_a_credential_in_the_hub_url(srv, monkeypatch, capsys, git_calls):
    monkeypatch.setattr(srv, "ARCH_HUB_URL", f"https://x-access-token:{TOKEN}@github.com/acme/hub.git")
    monkeypatch.setattr(srv, "arch_hub_ready", False)
    with TestClient(srv.app):
        pass
    out = capsys.readouterr().out
    assert TOKEN not in out
    assert "without credentials" in out
    assert git_calls == []
