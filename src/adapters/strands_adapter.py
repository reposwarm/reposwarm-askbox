"""Strands SDK adapter — uses custom arch-hub tools."""

import asyncio
import contextvars
import os
import threading
from botocore.config import Config as BotocoreConfig
from strands import Agent, tool
from strands.models.bedrock import BedrockModel
from strands.models.anthropic import AnthropicModel

from src.adapters import AgentAdapter
from src.arch_hub import ArchHub
from src.models import MODEL_TABLE, bedrock_model_for_region, bedrock_region


# Default Claude Sonnet 5.5 IDs, used when neither the caller nor MODEL_ID names a model.
# Bedrock: the cross-region inference profile (ACTIVE in `aws bedrock list-inference-profiles`).
DEFAULT_ANTHROPIC_MODEL, DEFAULT_BEDROCK_MODEL = MODEL_TABLE["sonnet"]
# Longest wait for one model response read, so a hung call ends instead of holding the job.
MODEL_READ_TIMEOUT_SECONDS = float(os.environ.get("MODEL_READ_TIMEOUT_SECONDS", "120"))


def resolve_model_id(model_id: str | None, use_bedrock: bool) -> str:
    """The caller's model, else MODEL_ID, else the default. Empty values count as unset."""
    default = DEFAULT_BEDROCK_MODEL if use_bedrock else DEFAULT_ANTHROPIC_MODEL
    return (model_id or "").strip() or os.environ.get("MODEL_ID", "").strip() or default


# Module-level arch hub reference for tools
_hub: ArchHub | None = None

# The status callback of the job this run belongs to. A context variable, not a
# plain global: each run's thread gets its own copy (asyncio.to_thread copies
# the context), so a run that timed out and is still working reports its tool
# calls to its own job, never to the job that runs next.
_on_status: contextvars.ContextVar = contextvars.ContextVar("on_status", default=None)
# Strands can run several tools at once, each in its own thread; the lock
# keeps the job's count right when two of them report at the same moment.
# The job does its counting inside the callback, so the lock is held while
# the callback runs. Re-entrant, so a callback that itself reports a tool
# call does not wait on the lock its own thread holds.
_report_lock = threading.RLock()


def _report_tool_call(name: str) -> None:
    """Tell the job a tool was called, in the text the Claude adapter also sends."""
    on_status = _on_status.get()
    if on_status:
        with _report_lock:
            on_status(f"Tool: {name}")


@tool
def list_repos() -> str:
    """List all repositories in the arch-hub with their summaries and available sections.
    Call this first to understand what repos are available before reading specific files.
    Returns a JSON manifest of all repos with name, summary, sections, and line count."""
    import json
    _report_tool_call("list_repos")
    if not _hub:
        return "Error: arch-hub not loaded"
    return json.dumps(_hub.get_manifest(), indent=2)


@tool
def read_arch(repo: str, section: str = "") -> str:
    """Read architecture documentation for a specific repository.
    Args:
        repo: Repository name (e.g., 'express', 'react', 'my-api')
        section: Optional section name to read (e.g., 'hl_overview', 'dependencies').
                 If empty, returns the full arch file.
    Use list_repos() first to see available repos and sections."""
    _report_tool_call("read_arch")
    if not _hub:
        return "Error: arch-hub not loaded"
    sec = section if section else None
    content = _hub.read_arch(repo, sec)
    if content is None:
        available = list(_hub.repos.keys())
        if repo not in available:
            return f"Error: repo '{repo}' not found. Available: {', '.join(available)}"
        return f"Error: section '{section}' not found in {repo}"
    return content


@tool
def search_arch(query: str, max_results: int = 20) -> str:
    """Search across all architecture files for a text query.
    Args:
        query: Search string (case-insensitive)
        max_results: Maximum number of results to return (default 20)
    Returns matching lines with surrounding context from across all repos."""
    _report_tool_call("search_arch")
    if not _hub:
        return "Error: arch-hub not loaded"
    results = _hub.search(query, max_results)
    if not results:
        return f"No results found for '{query}'"
    parts = [f"### {r['repo']} (line {r['line']})\n{r['context']}" for r in results]
    return f"Found {len(results)} matches:\n\n" + "\n\n---\n\n".join(parts)


class StrandsAdapter(AgentAdapter):
    """Agent adapter using the Strands SDK with custom arch-hub tools.

    Requires explicit tool definitions but supports any LLM provider
    (Anthropic, Bedrock, LiteLLM) via Strands model classes.
    """

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id

    async def ask(
        self,
        question: str,
        arch_hub_path: str,
        system_prompt: str,
        on_status: callable = None,
    ) -> str:
        global _hub
        _on_status.set(on_status)
        
        # Load arch-hub
        if on_status:
            on_status("Loading architecture files...")
        hub = ArchHub(arch_hub_path)
        hub.load()
        _hub = hub

        if on_status:
            on_status(f"Loaded {len(hub.repos)} architecture files")

        # Determine model
        use_bedrock = os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1"
        model_id = resolve_model_id(self.model_id, use_bedrock)
        # An empty AWS_REGION stays empty: boto3 then reads the AWS config file.
        region = bedrock_region() or os.environ.get("AWS_REGION", "us-east-1")
        if use_bedrock:
            model_id = bedrock_model_for_region(model_id, region)
        self.model_used = model_id
        if use_bedrock:
            model = BedrockModel(
                model_id=model_id,
                region_name=region,
                boto_client_config=BotocoreConfig(read_timeout=MODEL_READ_TIMEOUT_SECONDS),
            )
        else:
            model = AnthropicModel(
                model_id=model_id,
                client_args={"timeout": MODEL_READ_TIMEOUT_SECONDS},
            )

        agent = Agent(
            model=model,
            system_prompt=system_prompt,
            tools=[list_repos, read_arch, search_arch],
        )

        if on_status:
            on_status("Running agent...")

        # The agent call blocks for the whole run; keep it off the event loop
        # so /health and job polling still answer while it works.
        result = await asyncio.to_thread(agent, question)
        return str(result)
