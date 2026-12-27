import shutil
import subprocess
from pathlib import Path

from app.config import Settings
from app.ingest.repo_snapshot import build_snapshot
from app.ingest.repo_url import RepoRef
from tests.fakes import fake_aws_access_key, fake_generic_secret, fake_pem_block


def _init_fixture_repo(repo_dir: Path, env_secret: str, aws_key: str, pem: str) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# Demo App\n", encoding="utf-8")
    (repo_dir / "package.json").write_text('{"name":"demo"}\n', encoding="utf-8")
    (repo_dir / ".env").write_text(f"API_KEY={env_secret}\n", encoding="utf-8")
    (repo_dir / "config.ts").write_text(
        f'// line 1\nexport const k = "{aws_key}";\n{pem}\n',
        encoding="utf-8",
    )
    (repo_dir / "routes.js").write_text(
        "export function handler(req, res) { return res.json({ ok: true }); }\n",
        encoding="utf-8",
    )
    (repo_dir / "low.ts").write_text(
        f'export const api_key = "{fake_generic_secret()}";\n',
        encoding="utf-8",
    )
    nm = repo_dir / "node_modules" / "dep"
    nm.mkdir(parents=True)
    (nm / "index.js").write_text("module.exports = {};\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=str(repo_dir),
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=str(repo_dir),
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=str(repo_dir),
        check=True,
        stdout=subprocess.DEVNULL,
    )


def test_build_snapshot_sanitizes_secrets_skips_env_and_cleans_tmp(tmp_path: Path) -> None:
    """Snapshot drops HIGH-secret files, redacts LOW, never reads .env, and cleans temp dir."""
    env_secret = fake_generic_secret() + "_ENV"
    aws_key = fake_aws_access_key()
    pem = fake_pem_block()
    low_secret = fake_generic_secret()

    fixture = tmp_path / "fixture_repo"
    _init_fixture_repo(fixture, env_secret, aws_key, pem)
    clones_root = tmp_path / "tmp_clones"
    created_wrappers: list[Path] = []

    def _copy_clone(_ref: RepoRef, dest_root: Path, _settings: Settings) -> Path:
        wrapper = dest_root / "run-1"
        target = wrapper / "repo"
        shutil.copytree(fixture, target)
        created_wrappers.append(wrapper)
        return target

    settings = Settings(clone_tmp_dir=str(clones_root))
    snapshot = build_snapshot(
        "https://github.com/octocat/demo-app",
        settings,
        clone_fn=_copy_clone,
    )

    # Temp directory removed before returning.
    assert created_wrappers
    assert not created_wrappers[0].exists()

    by_path = {f.path: f for f in snapshot.files}
    assert ".env" not in by_path
    assert "routes.js" in by_path
    assert "config.ts" in by_path
    assert by_path["config.ts"].dropped is True
    assert by_path["config.ts"].text is None
    assert by_path["low.ts"].dropped is False
    assert by_path["low.ts"].text is not None
    assert "[REDACTED_SECRET]" in by_path["low.ts"].text

    # No fake secret appears anywhere in serialized snapshot JSON.
    serialized = snapshot.model_dump_json()
    assert env_secret not in serialized
    assert aws_key not in serialized
    assert pem not in serialized
    assert low_secret not in serialized

    rules = {(w.path, w.rule, w.severity) for w in snapshot.warnings}
    assert ("config.ts", "aws_access_key_id", "HIGH") in rules
    assert ("config.ts", "pem_private_key", "HIGH") in rules
    assert ("low.ts", "generic_secret_assignment", "LOW") in rules
    assert snapshot.stats.files_dropped_for_secrets == 1
    assert snapshot.stats.languages["javascript"] == 1
    assert snapshot.stats.languages["typescript"] == 2
