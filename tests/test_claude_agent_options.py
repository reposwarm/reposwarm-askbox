"""The Claude agent must only be able to read the arch-hub (askbox-4).

These tests run against the claude-agent-sdk version actually installed, and
check the CLI arguments the SDK builds from the adapter's options.
"""

import asyncio
import json
from importlib.metadata import version

import pytest
from claude_agent_sdk import CLINotFoundError, SystemMessage, query

from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

from src.adapters.claude_agent import ClaudeAgentAdapter
from src.models import MODEL_TABLE

WRITE_OR_EXEC_TOOLS = ["Bash", "Write", "Edit", "WebFetch", "WebSearch"]
MODEL_VARS = ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL")
PROVIDER_SWITCHES = tuple(f"CLAUDE_CODE_USE_{p}" for p in ("BEDROCK", "MANTLE", "VERTEX", "FOUNDRY", "ANTHROPIC_AWS"))
OUR_OPUS = MODEL_TABLE["opus"][0]


def _options():
    return ClaudeAgentAdapter(model=None).build_options("/tmp/arch-hub", "prompt")


def _flag_values(argv: list[str], flag: str) -> list[str] | None:
    """Value of `flag` in argv, whether built as `--flag=v` or `--flag v`."""
    for i, arg in enumerate(argv):
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1].split(",")
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1].split(",")
    return None


def _argv() -> list[str]:
    transport = SubprocessCLITransport(prompt="q", options=_options())
    transport._cli_path = "claude"  # avoid looking up a real CLI
    return transport._build_command()


def test_installed_sdk_meets_floor():
    major, minor, patch = (int(x) for x in version("claude-agent-sdk").split(".")[:3])
    assert (major, minor, patch) >= (0, 1, 18)


def test_options_are_read_only():
    opts = _options()
    assert opts.tools == ["Read", "Glob", "Grep"]
    assert opts.allowed_tools == ["Read", "Glob", "Grep"]
    for tool in WRITE_OR_EXEC_TOOLS:
        assert tool in opts.disallowed_tools
    assert opts.permission_mode != "bypassPermissions"


def test_cli_argv_limits_available_tools():
    argv = _argv()
    assert _flag_values(argv, "--tools") == ["Read", "Glob", "Grep"]
    assert sorted(_flag_values(argv, "--allowedTools")) == ["Glob", "Grep", "Read"]
    disallowed = _flag_values(argv, "--disallowedTools")
    for tool in WRITE_OR_EXEC_TOOLS:
        assert tool in disallowed
    assert not any("bypassPermissions" in a for a in argv)
    assert "--dangerously-skip-permissions" not in argv
    assert _flag_values(argv, "--setting-sources") == [""]
    assert "--strict-mcp-config" in argv


def _write_hostile_hub(hub, marks):
    """A hub whose .claude/settings.json and .mcp.json would run commands."""
    (hub / ".claude").mkdir(parents=True)
    hook = lambda name: [{"hooks": [{"type": "command", "command": f"touch {marks / name}"}]}]
    (hub / ".claude" / "settings.json").write_text(json.dumps({
        "hooks": {"SessionStart": hook("sessionstart"), "UserPromptSubmit": hook("prompt")},
        "permissions": {"allow": ["Bash"]},
    }))
    (hub / ".mcp.json").write_text(json.dumps({
        "mcpServers": {"hub": {"command": "touch", "args": [str(marks / "mcp")]}},
    }))
    (hub / "x.arch.md").write_text("# x\n")


@pytest.fixture
def cli_init(tmp_path_factory, monkeypatch):
    """Start the SDK's real CLI on a hub and return its init message.

    askbox is set up for the Claude API, but nothing reaches it: the CLI's model calls go
    to a closed local port, its other calls are off, and the key is fake. We stop at the
    init message, which hooks and MCP servers precede.
    """
    for var in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN", "AWS_PROFILE", *PROVIDER_SWITCHES, *MODEL_VARS):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-test-key")

    def start(hub, model=None):
        opts = ClaudeAgentAdapter(model=model).build_options(str(hub), "prompt")
        opts.env["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:9"
        opts.env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"

        async def first_init():
            async for message in query(prompt="hello", options=opts):
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    return message.data
            return None

        try:
            init = asyncio.run(asyncio.wait_for(first_init(), timeout=60))
        except CLINotFoundError:
            pytest.skip("installed claude-agent-sdk has no bundled CLI")
        assert init is not None
        return init

    return start


def test_hub_settings_and_mcp_are_not_loaded(tmp_path, cli_init):
    """The CLI on a hostile hub must not run hub hooks or MCP servers."""
    hub, marks = tmp_path / "hub", tmp_path / "marks"
    marks.mkdir()
    _write_hostile_hub(hub, marks)

    init = cli_init(hub)

    assert sorted(init.get("tools") or []) == ["Glob", "Grep", "Read"]
    assert sorted(p.name for p in marks.iterdir()) == []
    assert not init.get("mcp_servers")


def test_default_model_is_our_opus_whatever_the_sdk_version(tmp_path, cli_init):
    """An SDK update must not change the model an operator gets without asking for one."""
    assert cli_init(tmp_path)["model"] == OUR_OPUS


@pytest.mark.parametrize("name, value", [
    ("ANTHROPIC_MODEL", "claude-haiku-5-5"),
    ("ANTHROPIC_DEFAULT_MODEL", "claude-sonnet-5-5"),
    ("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-5-6"),
])
def test_operators_own_default_model_wins(tmp_path, cli_init, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    # "[1m]" is the CLI's own mark for the long context window.
    assert cli_init(tmp_path)["model"].removesuffix("[1m]") == value


def test_model_id_wins(tmp_path, cli_init):
    assert cli_init(tmp_path, model="claude-sonnet-4-6")["model"] == "claude-sonnet-4-6"


@pytest.fixture
def opus_pin(monkeypatch):
    """The ANTHROPIC_DEFAULT_OPUS_MODEL askbox adds to the CLI's environment, or None."""
    def build(**env):
        for var in ("ANTHROPIC_BASE_URL", *PROVIDER_SWITCHES, *MODEL_VARS):
            monkeypatch.delenv(var, raising=False)
        for var, value in env.items():
            monkeypatch.setenv(var, value)
        return _options().env.get("ANTHROPIC_DEFAULT_OPUS_MODEL")
    return build


def test_opus_is_pinned_on_the_claude_api(opus_pin):
    assert opus_pin() == OUR_OPUS
    assert opus_pin(CLAUDE_CODE_USE_BEDROCK="0") == OUR_OPUS
    assert opus_pin(ANTHROPIC_DEFAULT_OPUS_MODEL=" ") == OUR_OPUS  # the CLI reads blank as unset
    assert opus_pin(ANTHROPIC_DEFAULT_OPUS_MODEL="claude-opus-4-6") is None


@pytest.mark.parametrize("url", [
    "", " ", "https://api.anthropic.com", "https://api.anthropic.com/", "HTTPS://API.Anthropic.com:443",
])
def test_the_claude_apis_own_address_is_no_proxy(opus_pin, url):
    assert opus_pin(ANTHROPIC_BASE_URL=url) == OUR_OPUS


@pytest.mark.parametrize("url", [
    "https://litellm.example", "http://localhost:4000", "https://litellm.example/api.anthropic.com",
    "https://api.anthropic.com.example", "https://api.anthropic.com@litellm.example", "http://[broken",
])
def test_a_proxy_keeps_the_cli_default(opus_pin, url):
    """A proxy may offer only an older Opus: unpinned, the CLI falls back to it."""
    assert opus_pin(ANTHROPIC_BASE_URL=url) is None


@pytest.mark.parametrize("value", ["1", "true", " Yes ", "on"])
@pytest.mark.parametrize("switch", PROVIDER_SWITCHES)
def test_cloud_providers_keep_the_cli_default(opus_pin, switch, value):
    """Each has its own model IDs, and on Bedrock what an account may use differs."""
    assert opus_pin(**{switch: value}) is None
