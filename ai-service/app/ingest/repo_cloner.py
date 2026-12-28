"""Hardened shallow git clone wrapper with timeout, size watchdog, and safe cleanup.

Official documentation references for every flag and environment variable used:
- git-config (core.hooksPath, core.symlinks, protocol.file.allow, credential.helper,
  http.followRedirects, submodule.recurse): https://git-scm.com/docs/git-config
- git-clone (--depth, --single-branch, --no-tags): https://git-scm.com/docs/git-clone
- git environment variables (GIT_TERMINAL_PROMPT, GIT_CONFIG_NOSYSTEM, GIT_CONFIG_GLOBAL):
  https://git-scm.com/docs/git
- Git LFS smudge skip (GIT_LFS_SKIP_SMUDGE):
  https://git-lfs.com/docs/man/git-lfs-config.5.html
"""

import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from app.config import Settings
from app.ingest.repo_url import RepoRef

logger = logging.getLogger(__name__)

SIZE_POLL_INTERVAL_S = 0.5


class RepoIngestError(RuntimeError):
    """Base typed error carrying a non-secret fallback_reason string."""

    fallback_reason: str = "clone_failed"

    def __init__(self, message: str, *, fallback_reason: str | None = None) -> None:
        super().__init__(message)
        if fallback_reason is not None:
            self.fallback_reason = fallback_reason


class RepoNotFoundOrPrivateError(RepoIngestError):
    """Raised when a GitHub repo does not exist or requires authentication."""

    fallback_reason = "private_or_missing"


class RepoTooLargeError(RepoIngestError):
    """Raised when a cloned repo exceeds REPO_MAX_CLONE_MB."""

    fallback_reason = "too_large"


class CloneTimeoutError(RepoIngestError):
    """Raised when git clone exceeds REPO_CLONE_TIMEOUT_S."""

    fallback_reason = "timeout"


class CloneFailedError(RepoIngestError):
    """Raised when git clone fails for any non-auth, non-size, non-timeout reason."""

    fallback_reason = "clone_failed"


class UnsupportedRepoError(RepoIngestError):
    """Raised when a repo contains no supported JS/TS source files."""

    fallback_reason = "unsupported"


class _ProcessLike(Protocol):
    @property
    def pid(self) -> int: ...
    def poll(self) -> int | None: ...
    def communicate(
        self,
        input: str | None = None,
        timeout: float | None = None,
    ) -> tuple[str, str]: ...
    def wait(self, timeout: float | None = None) -> int: ...


ProcessRunner = Callable[
    [list[str], Mapping[str, str], Path],
    _ProcessLike,
]


def _on_rm_error(func: Callable[[str], object], path: str, _exc: BaseException) -> None:
    """Clear read-only attributes (common inside Windows .git/objects) before retrying removal."""
    with suppress(OSError):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)


def remove_tree_safe(path: Path) -> None:
    """Remove a directory tree reliably on Windows and POSIX."""
    if not path.exists():
        return
    with suppress(OSError):
        shutil.rmtree(path, onexc=_on_rm_error)


def dir_size_bytes(root: Path) -> int:
    """Compute total regular-file bytes beneath root without following symlinks."""
    total = 0
    if not root.exists():
        return 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))]
        for filename in filenames:
            full = os.path.join(dirpath, filename)
            if os.path.islink(full):
                continue
            with suppress(OSError):
                total += os.path.getsize(full)
    return total


def kill_process_tree(pid: int) -> None:
    """Kill a process and all descendants (taskkill /T /F on Windows, killpg on POSIX)."""
    if pid <= 0:
        return
    if sys.platform == "win32":
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10.0,
            )
    else:
        with suppress(OSError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)


def build_git_clone_command(
    ref: RepoRef,
    target_dir: Path,
    empty_hooks_dir: Path,
) -> list[str]:
    """Build hardened shallow single-branch git clone command from validated RepoRef.

    Flags (see https://git-scm.com/docs/git-config and https://git-scm.com/docs/git-clone):
    - core.hooksPath=<empty dir>: disables hooks cross-platform (Windows-safe, unlike /dev/null).
    - core.symlinks=false: checks out symlinks as plain text files instead of links.
    - protocol.file.allow=never: blocks local file:// transport.
    - credential.helper=: disables credential helpers so git never prompts or reads keychains.
    - http.followRedirects=initial: allows redirects only on the initial request.
    - submodule.recurse=false: never fetches submodules.
    - --depth 1 --single-branch --no-tags: minimal shallow checkout.
    """
    return [
        "git",
        "-c",
        f"core.hooksPath={empty_hooks_dir}",
        "-c",
        "core.symlinks=false",
        "-c",
        "protocol.file.allow=never",
        "-c",
        "credential.helper=",
        "-c",
        "http.followRedirects=initial",
        "-c",
        "submodule.recurse=false",
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--no-tags",
        "--",
        ref.canonical_url,
        str(target_dir),
    ]


def build_safe_git_env(empty_gitconfig: Path) -> dict[str, str]:
    """Build isolated git environment preventing prompts, LFS downloads, and config leaks.

    - GIT_TERMINAL_PROMPT=0: fail immediately instead of prompting for credentials.
    - GIT_LFS_SKIP_SMUDGE=1: never download Git LFS blobs during checkout.
    - GIT_CONFIG_NOSYSTEM=1: ignore system-level git config.
    - GIT_CONFIG_GLOBAL=<empty file>: ignore user-level ~/.gitconfig cross-platform.
    """
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = str(empty_gitconfig)
    return env


def _default_popen_runner(
    cmd: list[str],
    env: Mapping[str, str],
    cwd: Path,
) -> _ProcessLike:
    if sys.platform == "win32":
        return subprocess.Popen(
            cmd,
            env=dict(env),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return subprocess.Popen(
        cmd,
        env=dict(env),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )


def _classify_git_failure(stderr_text: str) -> RepoIngestError:
    """Map git stderr text to a typed error without leaking stderr in the message."""
    lowered = stderr_text.lower()
    auth_or_missing = (
        "repository not found",
        "authentication failed",
        "could not read username",
        "terminal prompts disabled",
        "permission denied",
        "not found",
        "returned error: 404",
        "returned error: 403",
        "returned error: 401",
    )
    if any(needle in lowered for needle in auth_or_missing):
        return RepoNotFoundOrPrivateError("Repository is private or does not exist")
    return CloneFailedError("Git clone failed")


def clone_repo(
    ref: RepoRef,
    dest_root: Path,
    settings: Settings,
    *,
    run: ProcessRunner | None = None,
    kill_fn: Callable[[int], None] = kill_process_tree,
    size_fn: Callable[[Path], int] = dir_size_bytes,
    poll_interval_s: float = SIZE_POLL_INTERVAL_S,
) -> Path:
    """Clone ref into a unique subdirectory under dest_root with hardened limits.

    On any error (timeout, size limit, git failure, unexpected exception), the
    created directory tree is removed before raising. On success, returns the
    cloned checkout path inside dest_root; callers must remove the wrapper dir
    returned by path.parent (or dest_root) in a finally block.
    """
    # Resolve to absolute paths so relative CLONE_TMP_DIR works with cwd=wrapper_dir.
    dest_root = dest_root.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    wrapper_dir = dest_root / run_id
    target_dir = wrapper_dir / "repo"
    empty_hooks_dir = wrapper_dir / "empty_hooks"
    empty_gitconfig = wrapper_dir / "empty_gitconfig"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    empty_hooks_dir.mkdir(parents=True, exist_ok=True)
    empty_gitconfig.write_text("", encoding="utf-8")

    cmd = build_git_clone_command(ref, target_dir, empty_hooks_dir)
    env = build_safe_git_env(empty_gitconfig)
    runner = run or _default_popen_runner
    max_bytes = settings.repo_max_clone_mb * 1024 * 1024
    timeout_s = float(settings.repo_clone_timeout_s)

    stop_watch = threading.Event()
    oversized = threading.Event()
    proc: _ProcessLike | None = None

    def _watchdog() -> None:
        while not stop_watch.wait(poll_interval_s):
            if proc is None or proc.poll() is not None:
                return
            if size_fn(target_dir) > max_bytes:
                oversized.set()
                kill_fn(proc.pid)
                return

    watcher = threading.Thread(target=_watchdog, daemon=True)
    succeeded = False
    try:
        logger.info("repo_clone_start owner=%s repo=%s", ref.owner, ref.repo)
        proc = runner(cmd, env, wrapper_dir)
        watcher.start()
        try:
            _stdout, stderr_text = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            stop_watch.set()
            kill_fn(proc.pid)
            with suppress(Exception):
                proc.wait(timeout=5.0)
            if oversized.is_set():
                logger.info("repo_clone_aborted reason=too_large")
                raise RepoTooLargeError(
                    f"Repository exceeded {settings.repo_max_clone_mb} MB limit"
                ) from exc
            logger.info("repo_clone_aborted reason=timeout")
            raise CloneTimeoutError(
                f"Repository clone timed out after {settings.repo_clone_timeout_s} s"
            ) from exc
        finally:
            stop_watch.set()
            watcher.join(timeout=2.0)

        if oversized.is_set():
            logger.info("repo_clone_aborted reason=too_large")
            raise RepoTooLargeError(f"Repository exceeded {settings.repo_max_clone_mb} MB limit")

        if size_fn(target_dir) > max_bytes:
            logger.info("repo_clone_aborted reason=too_large")
            raise RepoTooLargeError(f"Repository exceeded {settings.repo_max_clone_mb} MB limit")

        rc = proc.poll()
        if rc != 0:
            err = _classify_git_failure(stderr_text or "")
            logger.info("repo_clone_failed reason=%s", err.fallback_reason)
            raise err

        succeeded = True
        logger.info("repo_clone_done owner=%s repo=%s", ref.owner, ref.repo)
        return target_dir
    finally:
        stop_watch.set()
        if not succeeded:
            remove_tree_safe(wrapper_dir)
