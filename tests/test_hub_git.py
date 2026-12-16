"""Git handling for the arch-hub: which URLs and branches are accepted, and
where GITHUB_TOKEN may go.

The token is offered only to https://github.com, through a credential helper
in the child's environment. It must never reach another host, argv, the URL,
.git/config, global git config or an error message.
"""

import subprocess
from pathlib import Path

import pytest

from src import arch_hub
from src.arch_hub import HubError, clone_arch_hub, validate_branch, validate_hub_url

TOKEN = "FAKE_TOKEN_abc123"


@pytest.fixture
def git_home(tmp_path, monkeypatch):
    """Isolate git from the host's global and system config."""
    home = tmp_path / "home"
    home.mkdir()
    gitconfig = home / ".gitconfig"
    gitconfig.write_text("")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    return home


BAD_URLS = [
    "http://github.com/a/b.git",
    "ssh://git@github.com/a/b.git",
    "git@github.com:a/b.git",
    "git://github.com/a/b.git",
    "file:///srv/hub.git",
    "/srv/hub.git",
    "-u",
    "--upload-pack=touch /tmp/pwned",
    "--upload-pack=touch /tmp/pwned https://github.com/a/b.git",
    "https://x-access-token:secret@github.com/a/b.git",
    "https://user@github.com/a/b.git",
    "https://github.com@evil.example/a/b.git",
    "https://github.com\\@evil.example/a/b.git",
    "https://github.com%2eevil.example/a/b.git",
    "https://github.com:notaport/a/b.git",
    "https://github.com/a/b.git?x=1",
    "https://github.com/a/b.git#frag",
    "https://github.com/a/b.git\n--upload-pack=x",
    "https://github.com/a b.git",
    "https:///a/b.git",
    "https://github.com",
    "https://github.com/",
    "",
]


@pytest.mark.parametrize("url", BAD_URLS)
def test_refuses_non_https_credentials_and_option_like_urls(url):
    with pytest.raises(HubError) as e:
        validate_hub_url(url)
    # The message never echoes the URL (it may hold a secret).
    assert "secret" not in str(e.value) and "pwned" not in str(e.value)


@pytest.mark.parametrize("url", [
    "https://github.com/a/b.git",
    "https://GitHub.COM/a/b.git",
    "https://github.com./a/b.git",
    "https://github.com:443/a/b.git",
    "https://gitlab.example.com/g/hub.git",
])
def test_accepts_https_urls(url):
    assert validate_hub_url(url) == url


@pytest.mark.parametrize("branch", [
    "-b", "--upload-pack=x", "a..b", "a b", "a\nb", "", "a//b", "a/", "a.lock",
    "/a", "a/.b", "a@{1}", "a~1", "a^", "a:b", "a\\b", "refs/heads/../x",
])
def test_refuses_bad_branches(branch):
    with pytest.raises(HubError):
        validate_branch(branch)


@pytest.mark.parametrize("branch", ["main", "release/2026.12", "feature-x_1", "v1.2"])
def test_accepts_plain_branches(branch):
    assert validate_branch(branch) == branch


LOOKALIKE_URLS = [
    "https://github.com.evil.example/x.git",
    "https://evil.example/github.com/x.git",
    "https://evil.example/x.git?github.com",
    "https://notgithub.com/x.git",
    "https://api.github.com.evil.example/x.git",
    "https://gist.github.com/x.git",
    "https://gitlab.com/x.git",
]


@pytest.mark.parametrize("url", LOOKALIKE_URLS)
def test_no_token_for_other_hosts(git_home, url):
    env = arch_hub._git_env(url)
    assert TOKEN not in [v for k, v in env.items() if k != "GITHUB_TOKEN"]
    assert not any(k.startswith("GIT_CONFIG_KEY_") for k in env)


@pytest.mark.parametrize("url,origin", [
    ("https://github.com/a/b.git", "https://github.com"),
    ("https://GitHub.COM/a/b.git", "https://github.com"),
    ("https://github.com./a/b.git", "https://github.com."),
    ("https://github.com:443/a/b.git", "https://github.com:443"),
])
def test_token_scoped_to_the_exact_origin_and_kept_out_of_config(git_home, url, origin):
    env = arch_hub._git_env(url)
    keys = [env[k] for k in sorted(env) if k.startswith("GIT_CONFIG_KEY_")]
    values = [env[k] for k in sorted(env) if k.startswith("GIT_CONFIG_VALUE_")]
    assert keys == [f"credential.{origin}.helper"] * 2
    assert values[0] == ""  # drops the user's own helpers for this origin first
    assert all(TOKEN not in v for v in values)
    assert env[arch_hub._ENV_PASS] == TOKEN
    assert env["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.parametrize("url", ["https://github.com/a/b.git", "https://gitlab.example.com/a/b.git"])
def test_raw_token_vars_are_not_in_the_git_child_env(git_home, monkeypatch, url):
    monkeypatch.setenv("GH_TOKEN", "FAKE_GH_TOKEN")
    env = arch_hub._git_env(url)
    assert "GITHUB_TOKEN" not in env and "GH_TOKEN" not in env
    assert "FAKE_GH_TOKEN" not in env.values()


def test_appends_after_existing_git_config_count(git_home, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    env = arch_hub._git_env("https://github.com/a/b.git")
    assert "GIT_CONFIG_KEY_0" not in env and "GIT_CONFIG_KEY_2" in env
    assert env["GIT_CONFIG_COUNT"] == "4"


def _fill(env, url):
    """Ask real git which credential it would send for url."""
    parts = url.split("://", 1)
    hostpath = parts[1].split("/", 1)
    req = f"protocol={parts[0]}\nhost={hostpath[0]}\npath={hostpath[1] if len(hostpath) > 1 else ''}\n\n"
    r = subprocess.run(["git", "credential", "fill"], input=req, env=env,
                       capture_output=True, text=True, timeout=30)
    return r.stdout + r.stderr


@pytest.mark.parametrize("asked", [
    # Where git would ask for a credential: look-alike hosts, a redirect to
    # another host, another port, plain http, a subdomain.
    "https://github.com.evil.example/a/b.git",
    "https://evil.example/github.com/a/b.git",
    "https://github.com:8443/a/b.git",
    "http://github.com/a/b.git",
    "https://api.github.com/a/b.git",
    "https://codeload.github.com/a/b.git",
])
def test_git_offers_the_token_only_to_the_configured_origin(git_home, asked):
    env = arch_hub._git_env("https://github.com/a/b.git")
    assert f"password={TOKEN}" in _fill(env, "https://github.com/a/b.git")
    assert f"password={TOKEN}" in _fill(env, "https://GITHUB.com/a/b.git")
    assert TOKEN not in _fill(env, asked)


def test_users_own_credential_helper_never_sees_the_token(git_home, tmp_path):
    marker = tmp_path / "helper-called"
    subprocess.run(["git", "config", "--global", "credential.helper",
                    f"!f() {{ cat >> {marker}; }}; f"], check=True)
    env = arch_hub._git_env("https://github.com/a/b.git")
    assert f"password={TOKEN}" in _fill(env, "https://github.com/a/b.git")
    assert not marker.exists()


def _recording_run(calls, fail_stderr=None):
    def run(cmd, **kw):
        calls.append((cmd, kw))
        if fail_stderr is not None:
            raise subprocess.CalledProcessError(128, cmd, stderr=fail_stderr)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def test_clone_puts_token_only_in_child_env_and_ends_options(git_home, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arch_hub.subprocess, "run", _recording_run(calls))
    clone_arch_hub("https://github.com/a/b.git", str(tmp_path / "hub"), "main")
    (cmd, kw), = calls
    assert cmd[:2] == ["git", "clone"]
    assert cmd[cmd.index("--") + 1] == "https://github.com/a/b.git"
    assert not any(TOKEN in a for a in cmd)
    assert kw["env"][arch_hub._ENV_PASS] == TOKEN
    assert kw["timeout"] > 0


def test_update_of_private_hub_uses_the_same_auth_and_the_new_url_and_branch(git_home, tmp_path, monkeypatch):
    """askbox-7/-8: an existing clone fetches from the new URL with auth, then is re-pointed and reset."""
    hub = tmp_path / "hub"
    (hub / ".git").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(arch_hub.subprocess, "run", _recording_run(calls))
    clone_arch_hub("https://github.com/o/other.git", str(hub), "dev")
    cmds = [c for c, _ in calls]
    assert "fetch" in cmds[0] and cmds[0][-2:] == ["https://github.com/o/other.git",
                                                   "+refs/heads/dev:refs/remotes/origin/dev"]
    assert cmds[1][-4:] == ["remote", "set-url", "origin", "https://github.com/o/other.git"]
    assert "reset" in cmds[2] and "refs/remotes/origin/dev" in cmds[2]
    for cmd, kw in calls:
        assert not any(TOKEN in a for a in cmd)
        assert kw["env"][arch_hub._ENV_PASS] == TOKEN


def test_git_failure_message_has_no_token_and_no_argv(git_home, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arch_hub.subprocess, "run",
                        _recording_run(calls, fail_stderr=f"fatal: auth for {TOKEN} failed"))
    with pytest.raises(HubError) as e:
        clone_arch_hub("https://github.com/a/b.git", str(tmp_path / "hub"))
    msg = str(e.value)
    assert TOKEN not in msg and "--depth" not in msg
    assert msg.startswith("git clone failed (exit 128)")
    assert e.value.__cause__ is None and e.value.__suppress_context__


def _git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture
def local_remote(git_home, tmp_path, monkeypatch):
    """A bare repo on disk. file:// is refused for real use, so only this test
    lets it through, to run the real clone/update commands offline."""
    monkeypatch.setattr(arch_hub, "validate_hub_url", lambda u: u)
    bare = tmp_path / "remote.git"
    work = tmp_path / "work"
    _git("init", "-q", "--bare", "-b", "main", str(bare))
    _git("init", "-q", "-b", "main", str(work))
    _git("config", "user.email", "t@example.com", cwd=work)
    _git("config", "user.name", "t", cwd=work)
    (work / "one.arch.md").write_text("# one v1\n")
    _git("add", ".", cwd=work)
    _git("commit", "-qm", "v1", cwd=work)
    _git("push", "-q", f"file://{bare}", "main", cwd=work)
    return f"file://{bare}", work


def test_real_clone_then_refresh_follows_force_push_and_branch_change(local_remote, git_home, tmp_path):
    url, work = local_remote
    hub = tmp_path / "hub"
    global_before = (git_home / ".gitconfig").read_text()

    clone_arch_hub(url, str(hub))
    assert (hub / "one.arch.md").read_text() == "# one v1\n"

    (work / "one.arch.md").write_text("# one v2\n")
    (work / "two.arch.md").write_text("# two\n")
    _git("add", ".", cwd=work)
    _git("commit", "-q", "--amend", "-m", "v2", cwd=work)
    _git("push", "-q", "--force", url, "main", cwd=work)
    clone_arch_hub(url, str(hub))
    assert (hub / "one.arch.md").read_text() == "# one v2\n"
    assert (hub / "two.arch.md").exists()

    _git("checkout", "-q", "-b", "dev", cwd=work)
    (work / "two.arch.md").unlink()
    _git("commit", "-qam", "dev", cwd=work)
    _git("push", "-q", url, "dev", cwd=work)
    clone_arch_hub(url, str(hub), "dev")
    assert not (hub / "two.arch.md").exists()

    assert TOKEN not in (hub / ".git" / "config").read_text()
    assert (git_home / ".gitconfig").read_text() == global_before


def test_failed_fetch_keeps_the_old_origin(local_remote, tmp_path):
    url, _ = local_remote
    hub = tmp_path / "hub"
    clone_arch_hub(url, str(hub))
    with pytest.raises(HubError):
        clone_arch_hub(f"file://{tmp_path}/missing.git", str(hub))
    origin = subprocess.run(["git", "-C", str(hub), "remote", "get-url", "origin"],
                            capture_output=True, text=True).stdout.strip()
    assert origin == url
    assert (hub / "one.arch.md").exists()


def test_real_clone_ignores_option_like_branch(local_remote, tmp_path):
    url, _ = local_remote
    with pytest.raises(HubError):
        clone_arch_hub(url, str(tmp_path / "hub"), "--upload-pack=touch x")
    assert not Path("x").exists()


def test_arch_files_is_top_level_only(tmp_path):
    (tmp_path / "a.arch.md").write_text("# a")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.arch.md").write_text("# b")
    assert [p.name for p in arch_hub.arch_files(tmp_path)] == ["a.arch.md"]


def test_tools_module_removed():
    assert not (Path(arch_hub.__file__).parent / "tools").exists()



def test_clone_and_refresh_check_out_symlinks_as_plain_files(local_remote, tmp_path):
    """A hub link (here to an outside file) arrives as a plain file holding the link text."""
    url, work = local_remote
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret")
    (work / "l1.arch.md").symlink_to(outside)
    _git("add", ".", cwd=work)
    _git("commit", "-qm", "link 1", cwd=work)
    _git("push", "-q", url, "main", cwd=work)
    hub = tmp_path / "hub"
    clone_arch_hub(url, str(hub))
    assert not (hub / "l1.arch.md").is_symlink()
    assert (hub / "l1.arch.md").read_text() == str(outside)

    # A link added later arrives through fetch + reset, also as a plain file.
    (work / "l2.arch.md").symlink_to(outside)
    _git("add", ".", cwd=work)
    _git("commit", "-qm", "link 2", cwd=work)
    _git("push", "-q", url, "main", cwd=work)
    clone_arch_hub(url, str(hub))
    assert not (hub / "l2.arch.md").is_symlink()
    assert (hub / "l2.arch.md").read_text() == str(outside)


def test_refresh_of_an_older_clone_sets_core_symlinks_false_on_reset(git_home, tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    (hub / ".git").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(arch_hub.subprocess, "run", _recording_run(calls))
    clone_arch_hub("https://github.com/a/b.git", str(hub), "main")
    reset = calls[2][0]
    assert reset[reset.index("-c") + 1] == "core.symlinks=false"
    assert reset.index("-c") < reset.index("reset")


def test_git_error_names_the_command_after_global_options(git_home, tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    (hub / ".git").mkdir(parents=True)
    state = {"n": 0}

    def run(cmd, **kw):
        state["n"] += 1
        if "reset" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="boom")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(arch_hub.subprocess, "run", run)
    with pytest.raises(HubError) as e:
        clone_arch_hub("https://github.com/a/b.git", str(hub))
    assert str(e.value).startswith("git reset failed (exit 1)")
