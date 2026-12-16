"""Keep the Claude agent's file tools inside the arch-hub folder.

The CLI's Read, Glob and Grep tools take any path the model writes. This
module checks each call in a PreToolUse hook, in our own process, before the
CLI runs the tool, so a prompt or a hub file cannot talk the model past it.

A call is allowed only when every path it names stays in the hub folder in
two forms: as text with ".." applied (how the CLI resolves a path from its
working folder) and as a real path with symlinks followed (what the kernel
then opens). Glob and Grep refuse any ".." in their path, and are refused
while the folder they will search holds a symlink that points out of the hub. Any other tool, and any input this module cannot check, is
refused.

shortcut: not covered are a check-then-use race (a hub file swapped for a
symlink between the check and the CLI's open, for example by a hub refresh
during a job) and hard links in the hub to outside files (a real path cannot
show them). The model has no write tool, and git checks out neither, so only
whoever can write the hub folder on disk could do either.
"""

import os

MAX_PATH_LEN = 4096
# Most folder entries a Glob/Grep symlink scan walks before it refuses the call.
MAX_SCAN_ENTRIES = 100_000
FILE_TOOLS = ("Read", "Glob", "Grep")


class HubFenceError(ValueError):
    """The hub folder itself is not one the agent may be fenced to."""


class HubFence:
    def __init__(self, hub_path: str):
        root = os.path.realpath(hub_path)
        home = os.path.realpath(os.path.expanduser("~"))
        # A hub at / or anywhere above the home folder would put credentials inside the fence.
        if _is_within(home, root):
            raise HubFenceError(f"arch-hub path {hub_path!r} must not be / or hold the home folder")
        self.root = root
        # The hub path as the SDK passes it for the CLI's working folder. Relative
        # tool paths are joined to it as text, ".." first, before symlinks apply.
        # CLI 2.1.348 itself works in the real path (self.root) and sends real
        # absolute paths, so a path may sit under either one (see target()).
        self.cwd = os.path.abspath(hub_path)

    def target(self, path: str) -> str | None:
        """The real path the CLI would open for path, or None unless both forms stay in the hub.

        All must be in the hub: the text-normalized path (".." applied to the
        text, from the hub path as the CLI's working folder), its real path
        (symlinks followed), and the real path of the path as given (what the
        kernel opens if the CLI does not normalize first).
        """
        if not _plain(path) or path.startswith("~"):
            return None
        lexical = os.path.normpath(os.path.join(self.cwd, path))
        # Both halves are needed: a hub given as a symlink gets real absolute paths from the CLI.
        if not (_is_within(lexical, self.cwd) or _is_within(lexical, self.root)):
            return None
        try:
            real = os.path.realpath(lexical)
            raw = os.path.realpath(os.path.join(self.cwd, path))
        except (OSError, ValueError):  # ValueError: a NUL byte in the path
            return None
        return real if _is_within(real, self.root) and _is_within(raw, self.root) else None

    def inside(self, path: str) -> bool:
        return self.target(path) is not None

    def check(self, tool: str, tool_input: dict) -> str | None:
        """None when the call may run, else the reason it is refused."""
        if tool not in FILE_TOOLS:
            return f"tool {tool!r} is not allowed"
        if not isinstance(tool_input, dict):
            return "tool input is not an object"
        if tool == "Read":
            path = tool_input.get("file_path")
            if not isinstance(path, str) or not self.inside(path):
                return "file_path is outside the arch-hub folder"
            return None
        # Glob and Grep: an optional base folder, plus a glob that must stay relative.
        base = tool_input.get("path")
        if base is None or base == "":
            base = self.cwd
        if not isinstance(base, str) or _has_dotdot(base):
            return "path must not contain a '..' segment"
        searched = self.target(base)
        if searched is None:
            return "path is outside the arch-hub folder"
        pattern_key = "pattern" if tool == "Glob" else "glob"
        pattern = tool_input.get(pattern_key)
        if pattern is not None and not _relative_glob(pattern):
            return f"{pattern_key} must be a relative pattern with no '..' or '~'"
        # Scan the folder the CLI will really search.
        if self._escaping_link(searched):
            return "the arch-hub folder holds a symlink that points outside it"
        return None

    def _escaping_link(self, base: str) -> bool:
        """True when base, or anything under it, is a symlink leaving the hub (or the scan is too big)."""
        if not os.path.isdir(base):
            return False
        seen = 0
        for dirpath, dirnames, filenames in os.walk(base):
            for name in dirnames + filenames:
                seen += 1
                if seen > MAX_SCAN_ENTRIES:
                    return True
                full = os.path.join(dirpath, name)
                if os.path.islink(full) and not _is_within(os.path.realpath(full), self.root):
                    return True
        return False

    async def hook(self, input_data: dict, tool_use_id: str | None, context) -> dict:
        """PreToolUse hook for ClaudeAgentOptions(hooks=...): deny any call check() refuses."""
        reason = self.check(input_data.get("tool_name", ""), input_data.get("tool_input"))
        if reason is None:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": f"Refused: {reason}. Only files in the arch-hub folder can be read.",
            }
        }


def _plain(path) -> bool:
    return isinstance(path, str) and 0 < len(path) <= MAX_PATH_LEN


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _has_dotdot(path: str) -> bool:
    return ".." in path.replace("\\", "/").split("/")


def _relative_glob(pattern) -> bool:
    if not _plain(pattern) or pattern.startswith(("/", "~", "\\")):
        return False
    return not _has_dotdot(pattern)
