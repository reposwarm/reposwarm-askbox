"""Arch-hub management — clone, load, and index architecture files."""

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


# ---------------------------------------------------------------------------
# Git: one clone/update helper for the CLI, the server and ArchHub.
#
# GITHUB_TOKEN is offered only to https://github.com, through a credential
# helper set for that one origin in the child's environment
# (GIT_CONFIG_COUNT/KEY/VALUE). The token is never in argv, in the URL, in
# .git/config, in global git config, or in an error message.
# ---------------------------------------------------------------------------
_HOST_RE = re.compile(r"^[a-z0-9.-]+$")
# A plain branch name: no leading "-", no "..", "//", "@{", spaces or control characters.
_BRANCH_RE = re.compile(r"^(?!-)(?!.*\.\.)(?!.*//)(?!.*@\{)[A-Za-z0-9._/@+-]+$")
_ENV_USER = "ASKBOX_GIT_USERNAME"
_ENV_PASS = "ASKBOX_GIT_PASSWORD"
_HELPER = (
    '!f() { test "$1" = get || exit 0; '
    f'printf "username=%s\\npassword=%s\\n" "${_ENV_USER}" "${_ENV_PASS}"; }}; f'
)
GIT_TIMEOUT_SECONDS = int(os.environ.get("ARCH_HUB_GIT_TIMEOUT_SECONDS", "300"))
# A section heading as the RepoSwarm worker writes it: "# <name>", where the
# name is one word (hl_overview, DBs, APIs).
_SECTION_HEADING_RE = re.compile(r"^# ([A-Za-z0-9_]+)\s*$")


class HubError(Exception):
    """A clone or update failed, or its URL/branch was refused. Never carries a secret."""


def validate_hub_url(url: str) -> str:
    """Return the URL if it is https://host/path with no credentials, else raise HubError.

    The URL itself is never echoed back, since a bad one may hold a secret.
    """
    bad = HubError("arch-hub URL must be https://<host>/<path> without credentials, query or fragment")
    if not url or any(c.isspace() or ord(c) < 32 or c == "\\" for c in url):
        raise bad
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # raises ValueError on a bad port
    except ValueError:
        raise bad from None
    if (
        parts.scheme != "https"
        or not host
        or not _HOST_RE.match(host)
        or "@" in parts.netloc
        or parts.query
        or parts.fragment
        or not parts.path.strip("/")
    ):
        raise bad
    return url


def validate_branch(branch: str) -> str:
    """Return the branch if it is a plain branch name, else raise HubError."""
    if (
        not branch
        or not _BRANCH_RE.match(branch)
        or branch.endswith((".", "/", ".lock"))
        or branch.startswith("/")
        or "/." in branch
    ):
        raise HubError("arch-hub branch must be a plain branch name")
    return branch


def _git_env(url: str) -> dict[str, str]:
    """Environment for one git command against url (already validated)."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    # Our helper reads only _ENV_PASS, so no git child (or a user's gh helper) gets the raw token vars.
    for k in (_ENV_USER, _ENV_PASS, "GITHUB_TOKEN", "GH_TOKEN"):
        env.pop(k, None)
    token = os.environ.get("GITHUB_TOKEN", "")
    parts = urlsplit(url)
    if token and parts.hostname and parts.hostname.rstrip(".") == "github.com":
        origin = f"https://{parts.hostname}" + (f":{parts.port}" if parts.port else "")
        key = f"credential.{origin}.helper"
        base = int(os.environ.get("GIT_CONFIG_COUNT") or 0)
        # An empty helper first drops any helper from the user's config for this
        # origin, so the token is not handed to (or stored by) those helpers.
        env.update({
            f"GIT_CONFIG_KEY_{base}": key, f"GIT_CONFIG_VALUE_{base}": "",
            f"GIT_CONFIG_KEY_{base + 1}": key, f"GIT_CONFIG_VALUE_{base + 1}": _HELPER,
            "GIT_CONFIG_COUNT": str(base + 2),
            _ENV_USER: "x-access-token",
            _ENV_PASS: token,
        })
    return env


def _redact(text: str) -> str:
    token = os.environ.get("GITHUB_TOKEN", "")
    return text.replace(token, "***") if token else text


def _git(args: list[str], url: str) -> None:
    """Run one git command; raise HubError (no argv, secrets redacted) on failure."""
    i = 0
    while args[i] in ("-C", "-c"):  # skip global options to name the git command
        i += 2
    name = args[i]
    try:
        subprocess.run(
            ["git", *args], env=_git_env(url),
            capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise HubError(f"git {name} timed out after {GIT_TIMEOUT_SECONDS}s") from None
    except subprocess.CalledProcessError as e:
        detail = _redact((e.stderr or "").strip())[-500:]
        raise HubError(f"git {name} failed (exit {e.returncode}): {detail}") from None


def clone_arch_hub(url: str, path: str, branch: str = "main") -> None:
    """Clone the arch-hub into path, or bring an existing clone to url@branch.

    An existing clone fetches the branch from url (with the same credentials as
    a clone), and only then is origin set to url and the tree hard-reset, so a
    changed URL or branch, a force-push or a private hub all work, and a failed
    fetch leaves the clone as it was.
    """
    url = validate_hub_url(url)
    branch = validate_branch(branch)
    target = Path(path)
    if (target / ".git").exists():
        t = str(target)
        _git(["-C", t, "fetch", "--depth", "1", "--no-tags", url,
              f"+refs/heads/{branch}:refs/remotes/origin/{branch}"], url)
        _git(["-C", t, "remote", "set-url", "origin", url], url)
        _git(["-C", t, "-c", "core.symlinks=false", "reset", "--hard", "-q",
              f"refs/remotes/origin/{branch}", "--"], url)
    else:
        target.mkdir(parents=True, exist_ok=True)
        # Symlinks in the hub are checked out as plain files holding the link text.
        _git(["clone", "-c", "core.symlinks=false", "--depth", "1", "--no-tags", "--single-branch",
              "--branch", branch, "--", url, str(target)], url)


def arch_files(path: str | Path) -> list[Path]:
    """The hub's .arch.md files: top level only, as the loader and /health both count them.

    A symlink is kept only when it resolves to a regular file inside the hub, so
    a hub file cannot point the Strands tools at a file elsewhere on disk.
    """
    root = Path(path).resolve()
    return sorted(
        f for f in Path(path).glob("*.arch.md")
        if f.resolve().is_relative_to(root) and f.resolve().is_file()
    )


@dataclass
class RepoInfo:
    """Metadata about a single repo's architecture file."""
    name: str
    file_path: str
    sections: list[str] = field(default_factory=list)
    summary: str = ""
    line_count: int = 0
    size_bytes: int = 0


class ArchHub:
    """Manages a local clone of the arch-hub repository."""

    def __init__(self, path: str = "/tmp/arch-hub"):
        self.path = Path(path)
        self.repos: dict[str, RepoInfo] = {}
        self._loaded = False

    def clone(self, url: str, branch: str = "main") -> None:
        """Clone (or update) the arch-hub repo."""
        clone_arch_hub(url, str(self.path), branch)

    def load(self, repos_filter: list[str] | None = None) -> None:
        """Load and index all .arch.md files."""
        self.repos = {}
        for f in arch_files(self.path):
            name = f.stem.removesuffix(".arch")
            if repos_filter and name not in repos_filter:
                continue

            content = f.read_text(encoding="utf-8", errors="replace")
            sections = self._extract_sections(content)
            summary = self._extract_summary(content)

            self.repos[name] = RepoInfo(
                name=name,
                file_path=str(f),
                sections=sections,
                summary=summary,
                line_count=content.count("\n") + 1,
                size_bytes=f.stat().st_size,
            )
        self._loaded = True

    def get_manifest(self) -> list[dict]:
        """Return a manifest of all repos with metadata."""
        return [
            {
                "name": r.name,
                "summary": r.summary,
                "sections": r.sections,
                "lines": r.line_count,
            }
            for r in self.repos.values()
        ]

    def read_arch(self, repo: str, section: str | None = None) -> str | None:
        """Read a repo's arch file, optionally a specific section."""
        info = self.repos.get(repo)
        if not info:
            return None

        content = Path(info.file_path).read_text(encoding="utf-8", errors="replace")

        if section:
            return self._extract_section_content(content, section)

        return content

    def search(self, query: str, max_results: int = 20) -> list[dict]:
        """Search across all arch files for a query string."""
        results = []
        query_lower = query.lower()

        for repo_info in self.repos.values():
            content = Path(repo_info.file_path).read_text(
                encoding="utf-8", errors="replace"
            )
            lines = content.split("\n")
            for i, line in enumerate(lines):
                if query_lower in line.lower():
                    # Get context: 2 lines before and after
                    start = max(0, i - 2)
                    end = min(len(lines), i + 3)
                    context = "\n".join(lines[start:end])
                    results.append({
                        "repo": repo_info.name,
                        "line": i + 1,
                        "match": line.strip(),
                        "context": context,
                    })
                    if len(results) >= max_results:
                        return results

        return results

    def _section_starts(self, lines: list[str]) -> list[tuple[int, str]]:
        """Line index and name of each section heading in an arch file.

        The worker writes a heading as "# <name>" with an empty line before and
        after it. The model's own text has other "# " lines that are not
        headings: its title ("# Repository Analysis: X") and comments in code
        blocks ("# Install dependencies", or "# Linting" right above a command).

        shortcut: code fences are not tracked. Real files hold fences the model
        never closed, and tracking them would hide every section after one. A
        one-word comment with an empty line on both sides, inside a code block,
        is still taken as a heading; track fences if the worker starts to close them.
        """
        starts = []
        for i, line in enumerate(lines):
            match = _SECTION_HEADING_RE.match(line)
            if not match:
                continue
            blank_before = i == 0 or not lines[i - 1].strip()
            blank_after = i + 1 == len(lines) or not lines[i + 1].strip()
            if blank_before and blank_after:
                starts.append((i, match.group(1)))
        return starts

    def _extract_sections(self, content: str) -> list[str]:
        """Extract the section names from an arch file."""
        return [name for _, name in self._section_starts(content.split("\n"))]

    def _extract_summary(self, content: str) -> str:
        """Extract a one-line summary from the arch file."""
        # Look for Project Purpose or first meaningful paragraph after hl_overview
        in_overview = False
        for line in content.split("\n"):
            if "## Project Purpose" in line or "## Overview" in line:
                in_overview = True
                continue
            if in_overview and line.strip() and not line.startswith("#"):
                # Return first non-empty line after the header
                return line.strip()[:200]
            if in_overview and line.startswith("#"):
                break

        # Fallback: first non-header, non-empty line
        for line in content.split("\n"):
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("["):
                return stripped[:200]

        return ""

    def _extract_section_content(self, content: str, section: str) -> str | None:
        """Extract one section, from its heading to the next section heading.

        The section is found by its whole name; upper and lower case are the same.
        """
        lines = content.split("\n")
        starts = self._section_starts(lines)
        wanted = section.strip().lower()

        for n, (start, name) in enumerate(starts):
            if name.lower() == wanted:
                end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
                return "\n".join(lines[start:end])

        return None
