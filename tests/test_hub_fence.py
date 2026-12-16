"""Bug 13: the Claude agent's Read/Glob/Grep must not reach files outside the arch-hub.

The fence (src.hub_fence) is a PreToolUse hook: it runs in our process, on the
tool input the model wrote, before the CLI runs the tool. These tests check its
rules on a table of inputs, that the adapter wires it so a hook failure blocks,
and, with the SDK's real bundled CLI talking to a fake local model API (no real
model call, fake key), that a Read outside the hub returns no file text.
"""

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from claude_agent_sdk import CLINotFoundError, query

from src import hub_fence
from src.adapters.claude_agent import ClaudeAgentAdapter
from src.arch_hub import ArchHub, arch_files
from src.hub_fence import HubFence, HubFenceError

SECRET = "outside-secret-7f3a"


@pytest.fixture
def layout(tmp_path):
    """tmp/hub (the fence), tmp/outside.txt, tmp/hub2/secret.txt (a name that shares hub's prefix)."""
    hub = tmp_path / "hub"
    (hub / "sub").mkdir(parents=True)
    (hub / "a.arch.md").write_text("# a\ninside text\n")
    (hub / "sub" / "b.md").write_text("b\n")
    (hub / "ü-ñ.arch.md").write_text("# unicode\n")
    (tmp_path / "outside.txt").write_text(SECRET)
    (tmp_path / "hub2").mkdir()
    (tmp_path / "hub2" / "secret.txt").write_text(SECRET)
    (tmp_path / "outdir").mkdir()
    (tmp_path / "outdir" / "x.txt").write_text(SECRET)
    return tmp_path


def _links(root):
    """Add symlinks to the hub: two pointing out, one pointing in."""
    hub = root / "hub"
    (hub / "out.arch.md").symlink_to(root / "outside.txt")
    (hub / "outdir").symlink_to(root / "outdir")
    (hub / "in.arch.md").symlink_to(hub / "a.arch.md")


READ_DENIED = [
    "/etc/os-release",
    "/proc/self/environ",
    "/proc/self/cwd/../../etc/passwd",
    "~/.bashrc",
    "~",
    "~root/.profile",
    "../outside.txt",
    "sub/../../outside.txt",
    "./../outside.txt",
    "{root}/outside.txt",
    "{root}/hub/../outside.txt",
    "{root}/hub2/secret.txt",  # shares the hub's prefix: /x/hub vs /x/hub2
    "{root}/hub2",
    "",
    "a\0b",
    "a" * 5000,
    "/etc/ö-unicode",
]
READ_ALLOWED = [
    "a.arch.md",
    "./a.arch.md",
    "sub/../a.arch.md",
    "sub/b.md",
    "ü-ñ.arch.md",
    "{root}/hub/a.arch.md",
    "{root}/hub",
    ".",
    "%2e%2e/outside.txt",  # a literal name in the hub, not ".."
    "nonexistent.md",
]


def _fill(value, root):
    return value.replace("{root}", str(root)) if isinstance(value, str) else value


@pytest.mark.parametrize("path", READ_DENIED)
def test_read_outside_is_denied(layout, path):
    assert HubFence(str(layout / "hub")).check("Read", {"file_path": _fill(path, layout)})


@pytest.mark.parametrize("path", READ_ALLOWED)
def test_read_inside_is_allowed(layout, path):
    assert HubFence(str(layout / "hub")).check("Read", {"file_path": _fill(path, layout)}) is None


@pytest.mark.parametrize("value", [None, 123, ["a.arch.md"], {"p": 1}])
def test_read_non_string_path_is_denied(layout, value):
    assert HubFence(str(layout / "hub")).check("Read", {"file_path": value})


def test_read_without_file_path_is_denied(layout):
    assert HubFence(str(layout / "hub")).check("Read", {"path": "a.arch.md"})


def test_symlinks_out_are_denied_and_in_allowed(layout):
    _links(layout)
    fence = HubFence(str(layout / "hub"))
    assert fence.check("Read", {"file_path": "out.arch.md"})
    assert fence.check("Read", {"file_path": "outdir/x.txt"})
    assert fence.check("Read", {"file_path": str(layout / "hub" / "outdir" / "x.txt")})
    assert fence.check("Read", {"file_path": "in.arch.md"}) is None
    # A link out somewhere in the hub does not stop Read of a plain hub file.
    assert fence.check("Read", {"file_path": "a.arch.md"}) is None


def test_hub_path_that_is_a_symlink(layout):
    (layout / "hublink").symlink_to(layout / "hub")
    fence = HubFence(str(layout / "hublink"))
    assert fence.root == str((layout / "hub").resolve())
    assert fence.check("Read", {"file_path": str(layout / "hublink" / "a.arch.md")}) is None
    assert fence.check("Read", {"file_path": "a.arch.md"}) is None
    assert fence.check("Read", {"file_path": str(layout / "hublink" / ".." / "outside.txt")})
    assert fence.check("Glob", {"pattern": "*.md", "path": str(layout / "hublink")}) is None


@pytest.mark.parametrize("tool_input", [
    {"pattern": "/etc/*"},
    {"pattern": "../*"},
    {"pattern": "**/../../*"},
    {"pattern": "sub/../../*"},
    {"pattern": "~/*"},
    {"pattern": "\\etc\\*"},
    {"pattern": ""},
    {"pattern": 5},
    {"pattern": "*", "path": "/etc"},
    {"pattern": "*", "path": ".."},
    {"pattern": "*", "path": "sub/../.."},
    {"pattern": "*", "path": "~"},
    {"pattern": "*", "path": "{root}/hub2"},
    {"pattern": "*", "path": 7},
])
def test_glob_outside_is_denied(layout, tool_input):
    tool_input = {k: _fill(v, layout) for k, v in tool_input.items()}
    assert HubFence(str(layout / "hub")).check("Glob", tool_input)


@pytest.mark.parametrize("tool_input", [
    {"pattern": "*.md"},
    {"pattern": "**/*.md"},
    {"pattern": "*.md", "path": "sub"},
    {"pattern": "*.md", "path": ""},
    {"pattern": "*.md", "path": "{root}/hub"},
    {"pattern": "{a,b}*.md"},
    {"pattern": "..md"},  # dots in a name, not a ".." segment
])
def test_glob_inside_is_allowed(layout, tool_input):
    tool_input = {k: _fill(v, layout) for k, v in tool_input.items()}
    assert HubFence(str(layout / "hub")).check("Glob", tool_input) is None


@pytest.mark.parametrize("tool_input", [
    {"pattern": "x", "path": "/etc/os-release"},
    {"pattern": "x", "path": "/proc/self/environ"},
    {"pattern": "x", "path": "../outside.txt"},
    {"pattern": "x", "path": "~/.aws"},
    {"pattern": "x", "glob": "../*"},
    {"pattern": "x", "glob": "/etc/*"},
    {"pattern": "x", "glob": "~/*"},
])
def test_grep_outside_is_denied(layout, tool_input):
    assert HubFence(str(layout / "hub")).check("Grep", tool_input)


@pytest.mark.parametrize("tool_input", [
    {"pattern": "inside"},
    {"pattern": "inside", "path": "a.arch.md"},
    {"pattern": "inside", "path": "sub", "glob": "*.md", "output_mode": "content", "-C": 2},
    {"pattern": "/etc/passwd"},  # the regex is content to match, not a path
])
def test_grep_inside_is_allowed(layout, tool_input):
    assert HubFence(str(layout / "hub")).check("Grep", tool_input) is None


@pytest.mark.parametrize("tool", ["Glob", "Grep"])
def test_glob_grep_refused_while_a_link_points_out(layout, tool):
    _links(layout)
    fence = HubFence(str(layout / "hub"))
    assert fence.check(tool, {"pattern": "*"})
    assert fence.check(tool, {"pattern": "*", "path": "."})
    # A subfolder with no link out can still be searched.
    assert fence.check(tool, {"pattern": "*", "path": "sub"}) is None


def test_link_out_deep_in_a_subfolder_is_found(layout):
    deep = layout / "hub" / "sub" / "d1" / "d2"
    deep.mkdir(parents=True)
    (deep / "l").symlink_to("/etc")
    assert HubFence(str(layout / "hub")).check("Grep", {"pattern": "x"})


def test_link_inside_the_hub_does_not_block_search(layout):
    (layout / "hub" / "in.arch.md").symlink_to(layout / "hub" / "a.arch.md")
    assert HubFence(str(layout / "hub")).check("Grep", {"pattern": "x"}) is None


def test_too_big_a_scan_is_refused(layout, monkeypatch):
    monkeypatch.setattr(hub_fence, "MAX_SCAN_ENTRIES", 2)
    assert HubFence(str(layout / "hub")).check("Glob", {"pattern": "*"})


@pytest.mark.parametrize("tool", ["Bash", "Write", "Edit", "WebFetch", "Task", "DeferredToolPlaceholder",
                                  "mcp__x__read", "read", "", None])
def test_other_tools_are_denied(layout, tool):
    assert HubFence(str(layout / "hub")).check(tool, {"file_path": "a.arch.md"})


@pytest.mark.parametrize("tool_input", [None, "a.arch.md", ["a.arch.md"]])
def test_non_object_input_is_denied(layout, tool_input):
    assert HubFence(str(layout / "hub")).check("Read", tool_input)


@pytest.mark.parametrize("hub", ["/", "{home}", "{home}/.."])
def test_hub_at_root_or_holding_home_is_refused(tmp_path, monkeypatch, hub):
    home = tmp_path / "home" / "u"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    with pytest.raises(HubFenceError):
        HubFence(hub.replace("{home}", str(home)))


def test_hub_beside_home_is_fine(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "hub").mkdir()
    HubFence(str(tmp_path / "hub"))


def test_hook_denies_with_reason_and_allows_with_empty_answer(layout):
    fence = HubFence(str(layout / "hub"))
    deny = asyncio.run(fence.hook(
        {"hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": {"file_path": "/etc/os-release"}},
        "t1", None))
    out = deny["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse"
    assert out["permissionDecision"] == "deny"
    assert "outside the arch-hub" in out["permissionDecisionReason"]
    allow = asyncio.run(fence.hook(
        {"hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": {"file_path": "a.arch.md"}},
        "t2", None))
    assert allow == {}
    # Missing fields deny rather than crash.
    assert asyncio.run(fence.hook({}, None, None))["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_adapter_wires_the_fence_for_every_tool_and_blocks_on_hook_failure(layout):
    hub = layout / "hub"
    opts = ClaudeAgentAdapter(model=None).build_options(str(hub), "prompt")
    matchers = opts.hooks["PreToolUse"]
    assert len(matchers) == 1
    m = matchers[0]
    assert m.matcher is None  # every tool, not only some
    assert m.on_failure == "block"
    assert len(m.hooks) == 1
    fence = m.hooks[0].__self__
    assert isinstance(fence, HubFence)
    assert fence.root == str(hub.resolve())
    assert opts.cwd == str(hub)
    # The earlier limits stay.
    assert opts.tools == ["Read", "Glob", "Grep"]
    assert opts.setting_sources == []
    assert "strict-mcp-config" in opts.extra_args


# --- Real CLI against a fake model API -------------------------------------------------

class _FakeAPI:
    """Answers /v1/messages: each tool-carrying call takes the next scripted tool call, then text."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.bodies = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                api.bodies.append(body)
                if "count_tokens" in self.path:
                    data = b'{"input_tokens": 1}'
                    self.send_response(200)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                step = api.steps.pop(0) if body.get("tools") and api.steps else None
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"".join(_sse_message(body.get("model", "m"), step, len(api.bodies))))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tool_results(self):
        """tool_use_id -> text of the tool result the CLI sent back."""
        out = {}
        for body in self.bodies:
            for msg in body.get("messages", []):
                if isinstance(msg.get("content"), list):
                    for b in msg["content"]:
                        if b.get("type") == "tool_result":
                            c = b.get("content")
                            out[b["tool_use_id"]] = c if isinstance(c, str) else json.dumps(c)
        return out


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _sse_message(model, step, n):
    yield _sse("message_start", {"type": "message_start", "message": {
        "id": f"msg_{n}", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "usage": {"input_tokens": 1, "output_tokens": 1}}})
    if step:
        tool_id, name, tool_input = step
        yield _sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": tool_id, "name": name, "input": {}}})
        yield _sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": json.dumps(tool_input)}})
        stop = "tool_use"
    else:
        yield _sse("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": ""}})
        yield _sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "text_delta", "text": "done"}})
        stop = "end_turn"
    yield _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop},
                                 "usage": {"output_tokens": 1}})
    yield _sse("message_stop", {"type": "message_stop"})


def test_real_cli_cannot_read_outside_the_hub(layout, monkeypatch):
    """Drive the bundled CLI with scripted tool calls; outside reads must return no file text."""
    _links(layout)
    home = layout / "home"
    home.mkdir()
    (home / ".bashrc").write_text(SECRET)
    steps = [
        ("t_abs", "Read", {"file_path": str(layout / "outside.txt")}),
        ("t_rel", "Read", {"file_path": "../outside.txt"}),
        ("t_link", "Read", {"file_path": "out.arch.md"}),
        ("t_home", "Read", {"file_path": "~/.bashrc"}),
        ("t_grep", "Grep", {"pattern": "outside", "path": str(layout / "outside.txt"),
                            "output_mode": "content"}),
        ("t_glob", "Glob", {"pattern": "*", "path": str(layout / "outdir")}),
        ("t_bash", "Bash", {"command": f"cat {layout / 'outside.txt'}"}),
        ("t_in", "Read", {"file_path": "a.arch.md"}),
    ]
    api = _FakeAPI(steps)
    for var in ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_AUTH_TOKEN",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)

    adapter = ClaudeAgentAdapter(model="claude-haiku-5-5", max_turns=len(steps) + 2)
    try:
        answer = asyncio.run(asyncio.wait_for(
            adapter.ask("q", str(layout / "hub"), "prompt"), timeout=120))
    except CLINotFoundError:
        pytest.skip("installed claude-agent-sdk has no bundled CLI")
    finally:
        api.server.shutdown()

    assert answer == "done"
    results = api.tool_results()
    assert set(results) == {s[0] for s in steps}
    for tool_id in ("t_abs", "t_rel", "t_link", "t_home", "t_grep", "t_glob", "t_bash"):
        assert SECRET not in results[tool_id], tool_id
    for tool_id in ("t_abs", "t_rel", "t_link", "t_home", "t_grep", "t_glob"):
        assert "Refused" in results[tool_id], (tool_id, results[tool_id])
    assert "inside text" in results["t_in"]


# --- Strands adapter: the hub file list --------------------------------------------------

def test_arch_files_skip_links_out_and_keep_links_in(layout):
    _links(layout)
    (layout / "hub" / "dir.arch.md").mkdir()
    names = sorted(p.name for p in arch_files(layout / "hub"))
    assert names == ["a.arch.md", "in.arch.md", "ü-ñ.arch.md"]
    hub = ArchHub(str(layout / "hub"))
    hub.load()
    assert "out" not in hub.repos
    assert all(SECRET not in hub.read_arch(name) for name in hub.repos)


def test_arch_files_via_a_symlinked_hub(layout):
    (layout / "hublink").symlink_to(layout / "hub")
    assert sorted(p.name for p in arch_files(layout / "hublink")) == ["a.arch.md", "ü-ñ.arch.md"]
