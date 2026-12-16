"""Keep the Claude agent's file tools inside the arch-hub folder.

The CLI's Read, Glob and Grep tools take any path the model writes. This
module checks each call in a PreToolUse hook, in our own process, before the
CLI runs the tool, so a prompt or a hub file cannot talk the model past it.

A call is allowed only when every path it names resolves (symlinks and ".."
followed, as the kernel would) to the hub folder or a file under it. Glob
and Grep are refused while the searched folder holds a symlink that points
out of the hub. Any other tool, and any input this module cannot check, is
refused.

shortcut: a check-then-use race (a hub file swapped for a symlink between the
check and the CLI's open) is not covered. The model has no write tool, so only
whoever controls the hub folder on disk could do that.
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

    def inside(self, path: str) -> bool:
        """True when path (relative ones from the hub) resolves to the hub or under it."""
        if not _plain(path) or path.startswith("~"):
            return False
        try:
            real = os.path.realpath(os.path.join(self.root, path))
        except (OSError, ValueError):  # ValueError: a NUL byte in the path
            return False
        return _is_within(real, self.root)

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
            base = self.root
        if not isinstance(base, str) or not self.inside(base):
            return "path is outside the arch-hub folder"
        pattern_key = "pattern" if tool == "Glob" else "glob"
        pattern = tool_input.get(pattern_key)
        if pattern is not None and not _relative_glob(pattern):
            return f"{pattern_key} must be a relative pattern with no '..' or '~'"
        if self._escaping_link(os.path.realpath(os.path.join(self.root, base))):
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


def _relative_glob(pattern) -> bool:
    if not _plain(pattern) or pattern.startswith(("/", "~", "\\")):
        return False
    parts = pattern.replace("\\", "/").split("/")
    return ".." not in parts
