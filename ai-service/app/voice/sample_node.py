from typing import Literal

from pydantic import BaseModel


class QuestionNode(BaseModel):
    """Question Graph node used to ground live interview turns."""

    node_id: str
    source_mode: Literal["github", "resume_only"]
    node_type: Literal["code", "claim", "cross_check"]
    file_ref: str | None = None
    resume_claim: str | None = None
    concept: str
    seed_question: str
    expected_signals: list[str]
    common_wrong_answers: list[str] = []


# Placeholder node until Question Graph builder is implemented in T3.x.
SAMPLE_WEBHOOK_NODE = QuestionNode(
    node_id="sample-payment-webhook-hmac",
    source_mode="github",
    node_type="code",
    file_ref="src/routes/webhooks.ts:verifyWebhookSignature",
    resume_claim="Built Stripe payment webhook handler with signature verification.",
    concept="Raw-body HMAC webhook signature verification",
    seed_question=(
        "In verifyWebhookSignature inside src/routes/webhooks.ts, why do you need the raw "
        "request body before verifying the signature?"
    ),
    expected_signals=[
        "Verify HMAC-SHA256 over the exact unparsed raw request bytes before JSON parsing",
        "Use constant-time comparison (crypto.timingSafeEqual) to prevent timing attacks",
        "Check timestamp tolerance to defend against replay attacks",
        "Handle duplicate webhook delivery idempotently",
    ],
    common_wrong_answers=[
        "Parsing JSON first with express.json() and re-stringifying for signature verification",
        "Comparing HMAC hex strings with === instead of constant-time comparison",
    ],
)
