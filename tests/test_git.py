"""Repo and commit of the workspace, read from real local git repos."""

import subprocess

import pytest

from traceroot_antigravity import emit


@pytest.fixture(autouse=True)
def git_env(tmp_path, monkeypatch):
    """No global git config, and no repo or commit set from the environment."""
    for name in ("TRACEROOT_GIT_REPO", "TRACEROOT_GIT_REF", "GITHUB_REPOSITORY", "GITHUB_SHA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def git(cwd, *args) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_repo(tmp_path, url="https://github.com/o/r.git"):
    root = tmp_path / "repo"
    (root / "backend").mkdir(parents=True)
    git(root, "init", "-q")
    if url:
        git(root, "remote", "add", "origin", url)
    git(root, "commit", "-q", "--allow-empty", "-m", "init")
    return root, git(root, "rev-parse", "HEAD")


@pytest.mark.parametrize("folder", ["", "backend"], ids=["root", "subfolder"])
def test_repo_and_commit_from_workspace(tmp_path, folder):
    root, sha = make_repo(tmp_path)

    assert emit._resolve_git(str(root / folder)) == ["o/r", sha]


def test_worktree_has_repo_and_commit(tmp_path):
    root, sha = make_repo(tmp_path)
    git(root, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))

    assert emit._resolve_git(str(tmp_path / "wt")) == ["o/r", sha]


@pytest.mark.parametrize(
    "url",
    [
        "https://name@github.com/o/r.git",
        "git@github.com:o/r.git",
        "https://ghp_abc123:x-oauth-basic@github.com/o/r",
        "https://github.com/o/r/",
        "ssh://git@github.com/o/r.git",
    ],
    ids=["https-user", "scp-style", "https-token", "trailing-slash", "ssh-url"],
)
def test_remote_url_gives_repo_without_credentials(tmp_path, url):
    root, sha = make_repo(tmp_path, url)

    assert emit._resolve_git(str(root)) == ["o/r", sha]


def test_other_host_gives_no_repo(tmp_path):
    root, sha = make_repo(tmp_path, "https://gitlab.com/o/r.git")

    assert emit._resolve_git(str(root)) == [None, sha]


def test_folder_that_is_no_repo_gives_none(tmp_path):
    assert emit._resolve_git(str(tmp_path)) == [None, None]


def test_env_fills_in_without_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/ci")
    monkeypatch.setenv("GITHUB_SHA", "cafef00d")

    assert emit._resolve_git(str(tmp_path)) == ["acme/ci", "cafef00d"]


def test_no_workspace_ignores_hook_folder(tmp_path, monkeypatch):
    """With no folder open, the hook runs wherever it was started. That is not the user's repo."""
    root, _ = make_repo(tmp_path)
    monkeypatch.chdir(root)

    assert emit._resolve_git("") == [None, None]
