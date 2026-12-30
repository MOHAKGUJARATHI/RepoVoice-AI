import pytest

from app.interview.signal_match import match_signals


@pytest.mark.parametrize(
    ("answer", "signal", "expected"),
    [
        # Required prompt examples
        (
            "if the trial is still active it uses the trial limit, "
            "otherwise the limit of the user's subscription plan",
            "uses trialActive flag to choose trial or plan limits",
            True,
        ),
        (
            "if there is no token cookie we respond with a 401",
            "returns res.status(401).json when no token",
            True,
        ),
        # Spoken forms & identifier splitting
        (
            "I use jwt dot verify with the secret from the environment",
            "verifies JWT with secret",
            True,
        ),
        (
            "We store the session inside an http only cookie so scripts cannot read it",
            "httpOnly flag set on cookie",
            True,
        ),
        (
            "We store the session inside an http-only cookie",
            "httpOnly cookie storage",
            True,
        ),
        (
            "We decode the signed cookie and validate the user account",
            "verifies token and loads user",
            False,  # cookie is NOT auto-mapped to token; token missing!
        ),
        (
            "We decode the jwt and load the customer account from mongo",
            "verifies token and loads user",
            True,
        ),
        (
            "We persist the user record on req user after validating",
            "assigns user to req.user",
            True,
        ),
        (
            "It checks api_request_count against the monthly quota",
            "compares apiRequestCount against monthlyRequestCount",
            True,
        ),
        (
            "Our server-side rate-limiter caps each account at fifty calls",
            "rate limit per user",
            True,
        ),
        (
            "We loop through each provider one by one until one responds",
            "tries providers sequentially",
            True,
        ),
        (
            "It tries the backup provider instead when the primary throws",
            "fallback provider on error",
            True,
        ),
        (
            "We throw an exception and return a 403 forbidden status",
            "returns res.status(403) on error",
            True,
        ),
        (
            "Once someone hits the maximum allowed quota we respond with 429",
            "returns 429 when limit exceeded",
            True,
        ),
        (
            "The auth guard interceptor runs before the route handler",
            "authentication middleware before endpoint",
            True,
        ),
        (
            "We write the task document into our MongoDB collection",
            "stores tasks in MongoDB",
            True,
        ),
        (
            "It verifies the signatur before writing cookies",  # edit distance 1
            "verifies signature cookie",
            True,
        ),
        (
            "We check the expiration ttl on cached keys in redis",
            "redis cache expiry",
            True,
        ),
        (
            "Two requests arriving at the same time can cause a race condition",
            "handles concurrent requests",
            True,
        ),
        (
            "We check the incoming hmac signature to block duplicate webhook events",
            "webhook signature verification",
            True,
        ),
        (
            "I use bcrypt to hash passwords during signup",
            "password hashing with bcrypt",
            True,
        ),
        (
            "We check whether the value is valid",
            "check",  # low-info "check" kept when it's the only content word
            True,
        ),
        # Clear misses (unrelated or insufficient informative overlap)
        (
            "I tweaked button colors and spacing on the landing page with CSS",
            "verifies JWT with secret",
            False,
        ),
        (
            "We picked clean fonts and adjusted padding in the navbar footer",
            "stores tasks in MongoDB",
            False,
        ),
        (
            "We used Git branches and pushed tags right before the demo",
            "returns 429 error when exceeded",
            False,
        ),
        (
            "The frontend displays a loading spinner while waiting",
            "uses trialActive flag to choose trial or plan limits",
            False,
        ),
        (
            "I use express for something",
            "express routes handle requests",
            False,
        ),
    ],
)
def test_match_signals_spoken_pairs(answer: str, signal: str, expected: bool) -> None:
    res = match_signals(answer, [signal])
    assert res.hits == [expected]
    assert set(res.model_dump().keys()) == {"hits", "coverage"}


def test_match_signals_empty_cases() -> None:
    assert match_signals("anything", []).hits == []
    assert match_signals("anything", []).coverage == 0.0
    assert match_signals("", ["verifies JWT token"]).hits == [False]
    assert match_signals("jwt", ["   "]).hits == [False]
