import pytest


@pytest.fixture(autouse=True)
def _isolate_interview_graph_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure local .env INTERVIEW_GRAPH_PATH never leaks into unrelated unit/WS tests."""
    monkeypatch.setenv("INTERVIEW_GRAPH_PATH", "")
