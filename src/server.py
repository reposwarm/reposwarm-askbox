"""RepoSwarm Askbox HTTP server — persistent container that serves architecture questions."""

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.agent import (
    OutputDirError, SYSTEM_PROMPT, check_output_dir, clone_arch_hub, default_output_dir, get_adapter,
)
from src.arch_hub import HubError, arch_files, validate_hub_url
from src.models import ModelNotAllowed, resolve_request_model


# ---------------------------------------------------------------------------
# Config from env
# ---------------------------------------------------------------------------
ARCH_HUB_URL = os.environ.get("ARCH_HUB_URL", "")
ARCH_HUB_BRANCH = os.environ.get("ARCH_HUB_BRANCH", "main")
ARCH_HUB_PATH = os.environ.get("ARCH_HUB_PATH", "/tmp/arch-hub")
DEFAULT_ADAPTER = os.environ.get("ASKBOX_ADAPTER", "claude-agent-sdk")
DEFAULT_MODEL = os.environ.get("MODEL_ID", "").strip() or None
OUTPUT_DIR = default_output_dir()  # made absolute and checked at start (lifespan)
PORT = int(os.environ.get("ASKBOX_PORT", "8082"))


def _env_list(name: str) -> set[str]:
    return {v.strip() for v in os.environ.get(name, "").split(",") if v.strip()}


# What a request may choose. The configured value is always allowed; anything
# else must be listed by the operator.
ALLOWED_HUB_URLS = _env_list("ARCH_HUB_ALLOWED_URLS")
ALLOWED_HUB_BRANCHES = _env_list("ARCH_HUB_ALLOWED_BRANCHES")
# Job limits: questions waiting or running, finished jobs kept, how long a
# finished job is kept, and how long one question may run.
MAX_PENDING_JOBS = int(os.environ.get("ASKBOX_MAX_PENDING_JOBS", "20"))
MAX_STORED_JOBS = int(os.environ.get("ASKBOX_MAX_STORED_JOBS", "200"))
JOB_TTL_SECONDS = float(os.environ.get("ASKBOX_JOB_TTL_SECONDS", "3600"))
JOB_TIMEOUT_SECONDS = float(os.environ.get("ASKBOX_JOB_TIMEOUT_SECONDS", "900"))
# Size limits, so the stored jobs stay bounded in memory, not just in count.
MAX_QUESTION_CHARS = 20_000
MAX_REPOS = 100
MAX_ANSWER_CHARS = int(os.environ.get("ASKBOX_MAX_ANSWER_CHARS", "100000"))
MAX_ERROR_CHARS = 2_000
MAX_LIST_LIMIT = 200


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[truncated: {len(text) - limit} more characters]"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class AskStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    # "claude-agent" is what ask-cli's --adapter help names; it means claude-agent-sdk.
    adapter: Literal["claude-agent-sdk", "claude-agent", "strands"] | None = None
    model: str | None = Field(None, max_length=200)
    repos: list[Annotated[str, Field(max_length=200)]] | None = Field(
        None, max_length=MAX_REPOS, description="Filter to specific repos (not yet implemented)")


class AskJob(BaseModel):
    id: str
    question: str
    status: AskStatus
    adapter: str
    # The model asked for (or the configured default); once the agent has
    # answered, the model it really used.
    model: str | None = None
    answer: str | None = None
    error: str | None = None
    created_at: float
    started_at: float | None = None
    completed_at: float | None = None
    tool_calls: int = 0


class AskResponse(BaseModel):
    id: str
    status: AskStatus


class HealthResponse(BaseModel):
    status: str
    arch_hub_ready: bool
    arch_hub_path: str
    arch_hub_repos: int
    jobs_total: int
    jobs_running: int
    uptime_seconds: float


# ---------------------------------------------------------------------------
# In-memory job store
# ---------------------------------------------------------------------------
jobs: dict[str, AskJob] = {}
start_time: float = 0
arch_hub_ready: bool = False
arch_hub_repo_count: int = 0
# Serialize question execution and hub refreshes — one at a time, so a refresh
# never changes the hub while a question is reading it.
question_lock = asyncio.Lock()


def _prune_jobs() -> None:
    """Drop finished jobs past their TTL, then the oldest finished ones over the cap."""
    now = time.time()
    done = sorted(
        (j for j in jobs.values() if j.status in (AskStatus.completed, AskStatus.failed)),
        key=lambda j: j.completed_at or j.created_at,
    )
    for j in done:
        if now - (j.completed_at or j.created_at) > JOB_TTL_SECONDS:
            jobs.pop(j.id, None)
    done = [j for j in done if j.id in jobs]
    for j in done[: max(0, len(jobs) - MAX_STORED_JOBS)]:
        jobs.pop(j.id, None)


def _count_arch_files() -> int:
    return len(arch_files(ARCH_HUB_PATH))


# ---------------------------------------------------------------------------
# Lifespan: clone arch-hub on startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global arch_hub_ready, arch_hub_repo_count, start_time, OUTPUT_DIR
    start_time = time.time()

    # Fail at start, not after a question's model work, if answers cannot be saved.
    try:
        OUTPUT_DIR = str(check_output_dir(OUTPUT_DIR))
    except OutputDirError as e:
        print(f"[askbox] ERROR: {e}", flush=True)
        raise
    print(f"[askbox] Answers are saved to {OUTPUT_DIR}", flush=True)

    if ARCH_HUB_URL:
        try:
            # Validate before logging: a bad URL may hold a credential.
            validate_hub_url(ARCH_HUB_URL)
            print(f"[askbox] Cloning arch-hub from {ARCH_HUB_URL}...", flush=True)
            clone_arch_hub(ARCH_HUB_URL, ARCH_HUB_PATH, ARCH_HUB_BRANCH)
            # Count .arch.md files
            arch_hub_repo_count = _count_arch_files()
            arch_hub_ready = True
            print(f"[askbox] Arch-hub ready: {arch_hub_repo_count} repos indexed", flush=True)
        except Exception as e:
            print(f"[askbox] WARNING: Failed to clone arch-hub: {e}", flush=True)
            print("[askbox] Server starting anyway — set ARCH_HUB_URL or POST to /arch-hub/refresh", flush=True)
    else:
        print("[askbox] No ARCH_HUB_URL set — start without arch-hub, POST to /arch-hub/refresh later", flush=True)

    # Auto-detect existing arch files at ARCH_HUB_PATH (e.g. volume-mounted)
    if not arch_hub_ready:
        existing = _count_arch_files()
        if existing:
            arch_hub_repo_count = existing
            arch_hub_ready = True
            print(f"[askbox] Auto-detected {arch_hub_repo_count} repos at {ARCH_HUB_PATH}", flush=True)

    yield  # Server runs

    print("[askbox] Shutting down", flush=True)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RepoSwarm Askbox",
    description="Query architecture docs with AI",
    version="0.2.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health():
    _prune_jobs()
    running = sum(1 for j in jobs.values() if j.status == AskStatus.running)
    return HealthResponse(
        status="healthy",
        arch_hub_ready=arch_hub_ready,
        arch_hub_path=ARCH_HUB_PATH,
        arch_hub_repos=arch_hub_repo_count,
        jobs_total=len(jobs),
        jobs_running=running,
        uptime_seconds=round(time.time() - start_time, 1),
    )


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if not arch_hub_ready:
        raise HTTPException(status_code=503, detail="Arch-hub not loaded. Set ARCH_HUB_URL or POST /arch-hub/refresh")

    try:
        model = resolve_request_model(req.model)
    except ModelNotAllowed as e:
        raise HTTPException(status_code=400, detail=str(e))

    _prune_jobs()
    pending = sum(1 for j in jobs.values() if j.status in (AskStatus.queued, AskStatus.running))
    if pending >= MAX_PENDING_JOBS:
        raise HTTPException(status_code=429, detail=f"Too many questions in progress ({pending}); try again later")

    job_id = str(uuid.uuid4())[:8]
    adapter_name = req.adapter or DEFAULT_ADAPTER
    if adapter_name == "claude-agent":
        adapter_name = "claude-agent-sdk"
    job = AskJob(
        id=job_id,
        question=req.question,
        status=AskStatus.queued,
        adapter=adapter_name,
        model=model or DEFAULT_MODEL,
        created_at=time.time(),
    )
    jobs[job_id] = job

    # Run in background
    asyncio.create_task(_run_job(job, model))

    return AskResponse(id=job_id, status=AskStatus.queued)


@app.get("/ask/{job_id}", response_model=AskJob)
async def get_job(job_id: str):
    _prune_jobs()
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return jobs[job_id]


@app.get("/ask", response_model=list[AskJob])
async def list_jobs(limit: int = Query(20, ge=1, le=MAX_LIST_LIMIT), status: AskStatus | None = None):
    _prune_jobs()
    result = sorted(jobs.values(), key=lambda j: j.created_at, reverse=True)
    if status:
        result = [j for j in result if j.status == status]
    return result[:limit]


@app.post("/arch-hub/refresh")
async def refresh_arch_hub(url: str | None = None, branch: str | None = None):
    """Update the arch-hub from ARCH_HUB_URL/ARCH_HUB_BRANCH.

    A request may name another url or branch only if the operator listed it in
    ARCH_HUB_ALLOWED_URLS / ARCH_HUB_ALLOWED_BRANCHES.
    """
    global arch_hub_ready, arch_hub_repo_count, ARCH_HUB_URL, ARCH_HUB_BRANCH

    if url and url != ARCH_HUB_URL and url not in ALLOWED_HUB_URLS:
        raise HTTPException(status_code=400, detail="url is not allowed (operator: list it in ARCH_HUB_ALLOWED_URLS)")
    if branch and branch != ARCH_HUB_BRANCH and branch not in ALLOWED_HUB_BRANCHES:
        raise HTTPException(status_code=400, detail="branch is not allowed (operator: list it in ARCH_HUB_ALLOWED_BRANCHES)")

    hub_url = url or ARCH_HUB_URL
    hub_branch = branch or ARCH_HUB_BRANCH
    if not hub_url:
        raise HTTPException(status_code=400, detail="No arch-hub URL configured (set ARCH_HUB_URL)")

    async with question_lock:
        try:
            await asyncio.to_thread(clone_arch_hub, hub_url, ARCH_HUB_PATH, hub_branch)
        except HubError as e:
            print(f"[askbox] Arch-hub refresh failed: {e}", flush=True)
            raise HTTPException(status_code=500, detail=f"Failed to refresh arch-hub: {e}")
        ARCH_HUB_URL, ARCH_HUB_BRANCH = hub_url, hub_branch
        arch_hub_repo_count = _count_arch_files()
        arch_hub_ready = True
    return {"status": "refreshed", "repos": arch_hub_repo_count}


# ---------------------------------------------------------------------------
# Background job runner
# ---------------------------------------------------------------------------
async def _run_job(job: AskJob, model_override: str | None = None):
    """Execute a question job. Serialized via lock (one at a time)."""
    async with question_lock:
        job.status = AskStatus.running
        job.started_at = time.time()
        adapter = None

        try:
            model = model_override or DEFAULT_MODEL
            adapter = get_adapter(job.adapter, model)

            def on_status(msg: str):
                if "Tool:" in msg:
                    job.tool_calls += 1

            # shortcut: a Strands run is a thread that cannot be cancelled; on timeout
            # the job fails and the queue moves on, while the thread ends on its own
            # model read timeout (MODEL_READ_TIMEOUT_SECONDS).
            answer = await asyncio.wait_for(
                adapter.ask(
                    question=job.question,
                    arch_hub_path=ARCH_HUB_PATH,
                    system_prompt=SYSTEM_PROMPT,
                    on_status=on_status,
                ),
                timeout=JOB_TIMEOUT_SECONDS,
            )

            answer = _clip(answer or "", MAX_ANSWER_CHARS)
            job.answer = answer
            job.status = AskStatus.completed
            job.completed_at = time.time()

            # Save a copy to the output dir. The answer is already in the job,
            # so a failed save is logged and does not fail the job.
            try:
                output_path = Path(OUTPUT_DIR)
                output_path.mkdir(parents=True, exist_ok=True)
                (output_path / f"{job.id}.md").write_text(answer, encoding="utf-8")
            except OSError as e:
                print(f"[askbox] WARNING: job {job.id} answer not saved to {OUTPUT_DIR}: {e}", flush=True)

            elapsed = round(job.completed_at - job.started_at, 1)
            print(f"[askbox] Job {job.id} completed: {len(answer)} chars, {job.tool_calls} tool calls, {elapsed}s", flush=True)

        except asyncio.TimeoutError:
            job.status = AskStatus.failed
            job.error = f"Timed out after {JOB_TIMEOUT_SECONDS:g}s"
            job.completed_at = time.time()
            print(f"[askbox] Job {job.id} timed out", flush=True)
        except Exception as e:
            job.status = AskStatus.failed
            job.error = _clip(str(e), MAX_ERROR_CHARS)
            job.completed_at = time.time()
            print(f"[askbox] Job {job.id} failed: {job.error}", flush=True)
        finally:
            job.model = getattr(adapter, "model_used", None) or job.model


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------
def main():
    import uvicorn
    print(f"[askbox] Starting server on port {PORT}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
