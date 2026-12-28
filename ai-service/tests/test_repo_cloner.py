import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from app.config import Settings
from app.ingest.repo_cloner import (
    CloneFailedError,
    CloneTimeoutError,
    RepoNotFoundOrPrivateError,
    RepoTooLargeError,
    clone_repo,
    remove_tree_safe,
)
from app.ingest.repo_url import RepoRef


class _FakeProc:
    def __init__(
        self,
        *,
        returncode: int = 0,
        stderr: str = "",
        timeout_on_communicate: bool = False,
        sleep_s: float = 0.0,
    ) -> None:
        self.pid = 424242
        self._returncode = returncode
        self._stderr = stderr
        self._timeout_on_communicate = timeout_on_communicate
        self._sleep_s = sleep_s
        self._done = False

    def poll(self) -> int | None:
        return self._returncode if self._done else None

    def communicate(
        self,
        input: str | None = None,
        timeout: float | None = None,
    ) -> tuple[str, str]:
        if self._sleep_s > 0:
            time.sleep(self._sleep_s)
        if self._timeout_on_communicate:
            raise subprocess.TimeoutExpired(cmd="git", timeout=timeout or 1.0)
        self._done = True
        return "", self._stderr

    def wait(self, timeout: float | None = None) -> int:
        self._done = True
        return self._returncode


def _ref() -> RepoRef:
    return RepoRef(
        owner="octocat",
        repo="sample",
        canonical_url="https://github.com/octocat/sample",
    )


def test_clone_repo_passes_hardened_flags_and_env(tmp_path: Path) -> None:
    """Clone command and env include every required safety flag and isolated config."""
    captured_cmd: list[str] = []
    captured_env: dict[str, str] = {}
    captured_cwd: list[Path] = []

    def _runner(cmd: list[str], env: Mapping[str, str], cwd: Path) -> _FakeProc:
        captured_cmd.extend(cmd)
        captured_env.update(env)
        captured_cwd.append(cwd)
        return _FakeProc(returncode=0)

    settings = Settings(repo_max_clone_mb=50, repo_clone_timeout_s=30)
    checkout = clone_repo(_ref(), tmp_path / "clones", settings, run=_runner)
    try:
        assert captured_cmd[0] == "git"
        assert "core.symlinks=false" in captured_cmd
        assert "protocol.file.allow=never" in captured_cmd
        assert "credential.helper=" in captured_cmd
        assert "http.followRedirects=initial" in captured_cmd
        assert "submodule.recurse=false" in captured_cmd
        assert any(arg.startswith("core.hooksPath=") for arg in captured_cmd)
        hooks_arg = next(arg for arg in captured_cmd if arg.startswith("core.hooksPath="))
        hooks_path = Path(hooks_arg.split("=", 1)[1])
        assert hooks_path.is_dir()
        assert list(hooks_path.iterdir()) == []
        assert "--depth" in captured_cmd
        assert "1" in captured_cmd
        assert "--single-branch" in captured_cmd
        assert "--no-tags" in captured_cmd
        assert captured_cmd[-2] == "https://github.com/octocat/sample"

        assert captured_env["GIT_TERMINAL_PROMPT"] == "0"
        assert captured_env["GIT_LFS_SKIP_SMUDGE"] == "1"
        assert captured_env["GIT_CONFIG_NOSYSTEM"] == "1"
        gitconfig_path = Path(captured_env["GIT_CONFIG_GLOBAL"])
        assert gitconfig_path.is_file()
        assert gitconfig_path.read_text(encoding="utf-8") == ""
        assert checkout.parent == captured_cwd[0]
    finally:
        remove_tree_safe(checkout.parent)
    assert not checkout.parent.exists()


def test_clone_repo_timeout_kills_tree_and_cleans_dir(tmp_path: Path) -> None:
    """Timeout kills process tree, raises CloneTimeoutError, and removes temp directory."""
    killed_pids: list[int] = []
    clones_root = tmp_path / "clones"

    def _runner(_cmd: list[str], _env: Mapping[str, str], _cwd: Path) -> _FakeProc:
        return _FakeProc(timeout_on_communicate=True)

    settings = Settings(repo_clone_timeout_s=1)
    with pytest.raises(CloneTimeoutError) as exc_info:
        clone_repo(_ref(), clones_root, settings, run=_runner, kill_fn=killed_pids.append)

    assert exc_info.value.fallback_reason == "timeout"
    assert killed_pids == [424242]
    assert list(clones_root.iterdir()) == []


def test_clone_repo_size_watchdog_kills_and_cleans_dir(tmp_path: Path) -> None:
    """Size watchdog detects oversized clone directory, kills process, and cleans up."""
    killed_pids: list[int] = []
    clones_root = tmp_path / "clones"
    checks = 0

    def _growing_size(_path: Path) -> int:
        nonlocal checks
        checks += 1
        return 10 * 1024 * 1024 if checks >= 1 else 0

    def _runner(_cmd: list[str], _env: Mapping[str, str], _cwd: Path) -> _FakeProc:
        return _FakeProc(sleep_s=0.08)

    settings = Settings(repo_max_clone_mb=1, repo_clone_timeout_s=10)
    with pytest.raises(RepoTooLargeError) as exc_info:
        clone_repo(
            _ref(),
            clones_root,
            settings,
            run=_runner,
            kill_fn=killed_pids.append,
            size_fn=_growing_size,
            poll_interval_s=0.01,
        )

    assert exc_info.value.fallback_reason == "too_large"
    assert killed_pids == [424242]
    assert list(clones_root.iterdir()) == []


def test_clone_repo_never_leaks_stderr_and_classifies_private(tmp_path: Path) -> None:
    """Stderr secrets never appear in exception messages; private/missing mapped cleanly."""
    clones_root = tmp_path / "clones"
    secret_url_token = "SECRET_" + "TOKEN_" + "LEAK_TEST"

    def _runner_private(_cmd: list[str], _env: Mapping[str, str], _cwd: Path) -> _FakeProc:
        return _FakeProc(
            returncode=128,
            stderr=f"fatal: Repository not found for https://{secret_url_token}@github.com/a/b",
        )

    settings = Settings()
    with pytest.raises(RepoNotFoundOrPrivateError) as exc_info:
        clone_repo(_ref(), clones_root, settings, run=_runner_private)
    assert exc_info.value.fallback_reason == "private_or_missing"
    assert secret_url_token not in str(exc_info.value)
    assert list(clones_root.iterdir()) == []

    def _runner_generic(_cmd: list[str], _env: Mapping[str, str], _cwd: Path) -> _FakeProc:
        return _FakeProc(
            returncode=128,
            stderr=f"fatal: weird transport error {secret_url_token}",
        )

    with pytest.raises(CloneFailedError) as exc_info2:
        clone_repo(_ref(), clones_root, settings, run=_runner_generic)
    assert exc_info2.value.fallback_reason == "clone_failed"
    assert secret_url_token not in str(exc_info2.value)
    assert list(clones_root.iterdir()) == []
