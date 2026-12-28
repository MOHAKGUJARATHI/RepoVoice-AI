import pytest

from app.ingest.repo_url import InvalidRepoUrlError, RepoRef, validate_repo_url


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "https://github.com/octocat/hello-world",
            RepoRef(
                owner="octocat",
                repo="hello-world",
                canonical_url="https://github.com/octocat/hello-world",
            ),
        ),
        (
            "https://www.github.com/octocat/hello-world",
            RepoRef(
                owner="octocat",
                repo="hello-world",
                canonical_url="https://github.com/octocat/hello-world",
            ),
        ),
        (
            "https://github.com/octocat/hello-world.git",
            RepoRef(
                owner="octocat",
                repo="hello-world",
                canonical_url="https://github.com/octocat/hello-world",
            ),
        ),
        (
            "https://github.com/octocat/hello-world/",
            RepoRef(
                owner="octocat",
                repo="hello-world",
                canonical_url="https://github.com/octocat/hello-world",
            ),
        ),
    ],
)
def test_validate_repo_url_accepts_valid_github_urls(raw_url: str, expected: RepoRef) -> None:
    """Accepts HTTPS github.com / www.github.com repo URLs with optional .git or trailing /."""
    assert validate_repo_url(raw_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://github.com.evil.com/octocat/repo",
        "https://evilgithub.com/octocat/repo",
        "https://gist.github.com/octocat/123456",
        "https://raw.githubusercontent.com/octocat/repo/main/a.js",
        "http://github.com/octocat/repo",
        "https://user:pass@github.com/octocat/repo",
        "https://github.com:443/octocat/repo",
        "https://127.0.0.1/octocat/repo",
        "https://localhost/octocat/repo",
        "file:///tmp/octocat/repo",
        "git@github.com:octocat/repo.git",
        "ssh://git@github.com/octocat/repo.git",
        "https://github.com/octocat/repo with space",
        "https://github.com/octocat/repo\n",
        "https://github.com/octocat/repo/tree/main",
        "https://github.com/octocat/repo/issues",
        "https://github.com/octocat",
        "https://github.com/orgs/repo",
        "https://github.com/octocat/repo?tab=readme",
        "https://github.com/octocat/repo#section",
        "https://github.com/../repo",
    ],
)
def test_validate_repo_url_rejects_disallowed_urls(bad_url: str) -> None:
    """Rejects lookalikes, http, userinfo, ports, IPs, localhost, extra paths, and whitespace."""
    with pytest.raises(InvalidRepoUrlError) as exc_info:
        validate_repo_url(bad_url)
    assert exc_info.value.fallback_reason == "invalid_url"
