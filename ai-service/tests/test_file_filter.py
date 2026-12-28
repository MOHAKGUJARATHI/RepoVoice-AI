import builtins
import os
from pathlib import Path
from typing import Any

import pytest
from pytest import MonkeyPatch

from app.config import Settings
from app.ingest.file_filter import FilterStats, iter_candidate_files


def _write(path: Path, content: str | bytes = "export const ok = 1;\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def test_file_filter_never_opens_denied_files_and_skips_dirs(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Denied sensitive files are skipped by name before any open() call."""
    _write(tmp_path / "src" / "index.ts", "export const x = 1;\n")
    _write(tmp_path / "package.json", '{"name":"demo"}\n')
    _write(tmp_path / "README.md", "# Demo\n")
    _write(tmp_path / ".env.example", "API_KEY=your_api_key_here\n")

    denied_names = [
        ".env",
        ".env.local",
        "id_rsa",
        "server.pem",
        "credentials.json",
        "secrets.json",
        "infra.tfstate",
        "prod.key",
        "serviceAccountProd.json",
        ".npmrc",
    ]
    for name in denied_names:
        _write(tmp_path / name, "NEVER_READ_ME\n")

    _write(tmp_path / "node_modules" / "pkg" / "index.js", "module.exports = {};\n")
    _write(tmp_path / "dist" / "bundle.js", "console.log(1);\n")
    _write(tmp_path / "src" / "binary.js", b"abc\x00def")
    _write(tmp_path / "src" / "huge.ts", "export const x = 1;\n" * 600)
    _write(tmp_path / "src" / "minified.js", "x" * 5500)
    _write(tmp_path / "package-lock.json", "{}\n")

    opened_paths: list[str] = []
    real_open = builtins.open
    real_path_open = Path.open

    def _tracking_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened_paths.append(os.path.realpath(str(file)))
        return real_open(file, *args, **kwargs)  # pyright: ignore[reportUnknownVariableType]

    def _tracking_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        opened_paths.append(os.path.realpath(str(self)))
        return real_path_open(self, *args, **kwargs)  # pyright: ignore[reportUnknownVariableType]

    monkeypatch.setattr(builtins, "open", _tracking_open)
    monkeypatch.setattr(Path, "open", _tracking_path_open)

    # Pass _env_file=None so pydantic-settings does not read the repo's own .env during the test.
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        repo_max_file_kb=8,
        repo_max_files=50,
        repo_max_total_read_mb=1,
    )
    stats = FilterStats()
    candidates = list(iter_candidate_files(tmp_path, settings, stats=stats))
    paths = [c.path_rel for c in candidates]

    assert "src/index.ts" in paths
    assert "package.json" in paths
    assert "README.md" in paths
    assert ".env.example" in paths
    for name in denied_names:
        assert name not in paths
        assert os.path.realpath(str(tmp_path / name)) not in opened_paths
    assert os.path.realpath(str(tmp_path / "src" / "index.ts")) in opened_paths

    assert stats.skipped_by_reason["denied_sensitive_file"] == len(denied_names)
    assert stats.skipped_by_reason["skipped_dir"] >= 2
    assert stats.skipped_by_reason["binary"] == 1
    assert stats.skipped_by_reason["file_too_large"] == 1
    assert stats.skipped_by_reason["minified"] == 1
    assert stats.skipped_by_reason["lock_or_generated"] == 1


def test_file_filter_skips_symlinks(tmp_path: Path) -> None:
    """Symlinks inside repo are skipped."""
    target = tmp_path / "outside.ts"
    repo_dir = tmp_path / "repo"
    _write(target, "export const secret = 1;\n")
    _write(repo_dir / "real.ts", "export const ok = 1;\n")
    link = repo_dir / "link.ts"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this environment")

    stats = FilterStats()
    paths = [c.path_rel for c in iter_candidate_files(repo_dir, Settings(), stats=stats)]
    assert paths == ["real.ts"]
    assert stats.skipped_by_reason["symlink_or_outside_root"] >= 1


def test_file_filter_enforces_max_files_and_total_bytes(tmp_path: Path) -> None:
    """Max files and max total read MB caps stop yielding with accurate skip stats."""
    for i in range(5):
        _write(tmp_path / f"f{i}.ts", "export const a = 1;\n")

    stats_files = FilterStats()
    kept_files = list(
        iter_candidate_files(tmp_path, Settings(repo_max_files=2), stats=stats_files)
    )
    assert len(kept_files) == 2
    assert stats_files.skipped_by_reason["max_files_cap"] == 3

    big_dir = tmp_path / "big"
    # Multi-line content so files exceed byte budget without triggering the minified-line check.
    big_content = "export const lineValue = 1234567890;\n" * 17000
    _write(big_dir / "a.ts", big_content)
    _write(big_dir / "b.ts", big_content)
    stats_bytes = FilterStats()
    kept_bytes = list(
        iter_candidate_files(
            big_dir,
            Settings(repo_max_file_kb=1000, repo_max_total_read_mb=1),
            stats=stats_bytes,
        )
    )
    assert len(kept_bytes) == 1
    assert stats_bytes.skipped_by_reason["max_total_bytes_cap"] == 1


def test_file_filter_allows_python_docker_and_ci_files(tmp_path: Path) -> None:
    """Python sources/manifests and docker/ci presence files are allowed with proper tags."""
    _write(tmp_path / "app" / "main.py", "def ok():\n    return True\n")
    _write(tmp_path / "requirements.txt", "fastapi>=0.115\n")
    _write(tmp_path / "pyproject.toml", '[project]\nname = "demo"\n')
    _write(tmp_path / "Dockerfile", "FROM python:3.12-slim\n")
    _write(tmp_path / "docker-compose.yml", "services:\n  api:\n    build: .\n")
    _write(tmp_path / ".github" / "workflows" / "ci.yml", "name: CI\n")
    _write(tmp_path / "Procfile", "web: uvicorn app.main:app\n")
    _write(tmp_path / "notes.txt", "ignored\n")

    found = {c.path_rel: c.language for c in iter_candidate_files(tmp_path, Settings())}
    assert found["app/main.py"] == "python"
    assert found["requirements.txt"] == "requirements"
    assert found["pyproject.toml"] == "toml"
    assert found["Dockerfile"] == "docker"
    assert found["docker-compose.yml"] == "docker"
    assert found[".github/workflows/ci.yml"] == "ci"
    assert found["Procfile"] == "docker"
    assert "notes.txt" not in found
