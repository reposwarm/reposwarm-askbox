"""Claude Agent SDK adapter — read-only built-in tools only (Read/Glob/Grep)."""

import asyncio
import os
from urllib.parse import urlsplit

from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, ResultMessage, HookMatcher

from src.adapters import AgentAdapter
from src.hub_fence import HubFence
from src.models import MODEL_TABLE, bedrock_model_for_region, bedrock_region


READ_ONLY_TOOLS = ["Read", "Glob", "Grep"]
DISALLOWED_TOOLS = [
    "Bash",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "WebFetch",
    "WebSearch",
    "Task",
]

# Server env the agent CLI keeps: model access (direct API key or proxy;
# Bedrock with keys, a profile, a Bedrock API key, ECS task-role or web-identity
# credentials) and what a process needs to run (paths, locale, CA certs, proxy).
CLI_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE_", "AWS_", "LC_", "XDG_")
CLI_ENV_NAMES = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TZ", "TMPDIR", "TERM",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "NODE_USE_SYSTEM_CA",
    "ECS_CONTAINER_METADATA_URI", "ECS_CONTAINER_METADATA_URI_V4",
})


def cli_env(environ=None) -> dict[str, str]:
    """options.env that blanks every server variable the agent CLI does not need.

    The SDK always starts the CLI with the whole server env and lets
    options.env only override values, not remove names. So GITHUB_TOKEN,
    GH_TOKEN and any other app secret reach the CLI as empty strings.
    """
    environ = os.environ if environ is None else environ
    return {k: "" for k in environ if k not in CLI_ENV_NAMES and not k.startswith(CLI_ENV_PREFIXES)}


# With one of these on, the CLI talks to another provider than the Claude API.
CLOUD_PROVIDER_SWITCHES = (
    "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_MANTLE", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
)


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def uses_claude_api() -> bool:
    """True when the CLI talks to the Claude API itself: no cloud provider, no proxy."""
    if any(_env(name).lower() in ("1", "true", "yes", "on") for name in CLOUD_PROVIDER_SWITCHES):
        return False
    base_url = _env("ANTHROPIC_BASE_URL")
    try:
        return not base_url or urlsplit(base_url).hostname == "api.anthropic.com"
    except ValueError:  # not a URL
        return False


def opus_pin() -> dict[str, str]:
    """options.env that ties the CLI's default model, `opus`, to our table's version.

    Without it each claude-agent-sdk update can change the model, to one the
    organization may not use. Empty when the operator pinned a version.

    A pinned model has no fallback: if it is refused, the question fails. So it is
    also empty on a cloud provider or behind a proxy, where the models an account or
    key may use differ. There the CLI's own default stays, which an SDK update can
    change and which can fall back to an older Opus.
    """
    if not uses_claude_api() or _env("ANTHROPIC_DEFAULT_OPUS_MODEL"):
        return {}
    return {"ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL_TABLE["opus"][0]}


class ClaudeAgentAdapter(AgentAdapter):
    """Agent adapter using the Claude Agent SDK.

    The agent explores the arch-hub directory with read-only tools only.
    `tools` limits which built-in tools exist at all (so Bash, Write, Edit,
    WebFetch etc. are not offered to the model); `disallowed_tools` denies
    them again as a second layer. No `bypassPermissions`. Settings files
    (hooks) and MCP config in the hub are not loaded, since the hub is
    cloned content and those files can run commands. A PreToolUse hook
    (src.hub_fence) refuses any Read/Glob/Grep call whose path resolves
    outside the arch-hub folder, and any other tool; if the hook fails, the
    call is blocked.
    """

    def __init__(self, model: str | None = None, max_turns: int = 50):
        self.model = model
        self.max_turns = max_turns

    def build_options(self, arch_hub_path: str, system_prompt: str) -> ClaudeAgentOptions:
        fence = HubFence(arch_hub_path)
        env = cli_env() | opus_pin()
        if os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1":
            if self.model:
                self.model = bedrock_model_for_region(self.model, bedrock_region())
            # With no model set, the CLI reads ANTHROPIC_MODEL itself.
            given = os.environ.get("ANTHROPIC_MODEL", "")
            mapped = bedrock_model_for_region(given, bedrock_region())
            if mapped != given:
                env["ANTHROPIC_MODEL"] = mapped
        options = ClaudeAgentOptions(
            tools=list(READ_ONLY_TOOLS),
            allowed_tools=list(READ_ONLY_TOOLS),
            disallowed_tools=list(DISALLOWED_TOOLS),
            # Never load .claude settings (hooks, permissions) from the hub or the user.
            setting_sources=[],
            # Ignore .mcp.json in the hub and any user MCP config.
            extra_args={"strict-mcp-config": None},
            # Only model-access and process variables keep their values (see cli_env).
            env=env,
            # Every tool call (no matcher) goes through the fence; a hook error blocks the call.
            hooks={"PreToolUse": [HookMatcher(matcher=None, hooks=[fence.hook], on_failure="block")]},
            system_prompt=system_prompt,
            cwd=arch_hub_path,
            max_turns=self.max_turns,
        )
        if self.model:
            options.model = self.model
        return options

    async def ask(
        self,
        question: str,
        arch_hub_path: str,
        system_prompt: str,
        on_status: callable = None,
    ) -> str:
        options = self.build_options(arch_hub_path, system_prompt)
        self.model_used = self.model  # what is sent, also when the run fails

        result_text = ""
        tool_calls = 0

        async for message in query(prompt=question, options=options):
            if isinstance(message, AssistantMessage):
                # With no model set, the CLI picks its own default: record the
                # model it reports. A set model is kept as given (the CLI reports
                # the plain name, e.g. claude-haiku-5-5 for a Bedrock ID).
                if not self.model and getattr(message, "model", None):
                    self.model_used = message.model
                for block in message.content:
                    if hasattr(block, "name"):
                        tool_calls += 1
                        if on_status:
                            on_status(f"Tool: {block.name} (call #{tool_calls})")
            elif isinstance(message, ResultMessage):
                result_text = message.result if hasattr(message, "result") else ""

        if not result_text:
            return "Error: Agent completed without producing a result."

        return result_text
