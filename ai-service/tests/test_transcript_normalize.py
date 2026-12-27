import pytest

from app.voice.transcript_normalize import normalize_tech_transcript


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("express dot JSON", "express.json"),
        ("Express dot raw", "Express.raw"),
        ("req dot body", "req.body"),
        ("a dot on the screen", "a dot on the screen"),
        ("hmac", "HMAC"),
        ("mongodb", "MongoDB"),
        ("", ""),
        (
            "I walked to the park and read the rest of my book yesterday.",
            "I walked to the park and read the rest of my book yesterday.",
        ),
        (
            "We parsed express dot JSON and checked hmac with jwt in mongodb.",
            "We parsed express.json and checked HMAC with JWT in MongoDB.",
        ),
        ("req dot body dot id", "req.body.id"),
    ],
)
def test_normalize_tech_transcript(raw: str, expected: str) -> None:
    """Verify allowlist dot normalization, canonical tech casing, and prose preservation."""
    assert normalize_tech_transcript(raw) == expected
