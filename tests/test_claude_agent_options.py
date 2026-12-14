"""The Claude agent must only be able to read the arch-hub (askbox-4).

These tests run against the claude-agent-sdk version actually installed, and
check the CLI arguments the SDK builds from the adapter's options.
"""

from importlib.metadata import version

from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

from src.adapters.claude_agent import ClaudeAgentAdapter

WRITE_OR_EXEC_TOOLS = ["Bash", "Write", "Edit", "WebFetch", "WebSearch"]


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
