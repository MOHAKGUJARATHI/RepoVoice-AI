import pytest

from app.interview.intents import TurnIntent, classify_turn


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # repeat_request
        ("Can you repeat that?", "repeat_request"),
        ("Could you repeat the question please", "repeat_request"),
        ("Say that again.", "repeat_request"),
        ("Sorry?", "repeat_request"),
        ("Pardon", "repeat_request"),
        ("Pardon me?", "repeat_request"),
        # clarify_request
        ("What do you mean by that?", "clarify_request"),
        ("Can you rephrase that question?", "clarify_request"),
        ("I didn't understand what you are asking.", "clarify_request"),
        ("Could you clarify that part?", "clarify_request"),
        # skip_request
        ("Let's move on to the next one.", "skip_request"),
        ("Next question please", "skip_request"),
        ("skip", "skip_request"),
        ("I'd rather not answer this question.", "skip_request"),
        # finish_request
        ("End the interview", "finish_request"),
        ("I'd like to stop now.", "finish_request"),
        ("That's all", "finish_request"),
        # non_answer
        ("", "non_answer"),
        ("yes", "non_answer"),
        ("I don't know much about that topic.", "non_answer"),
        ("I'm not sure how that works in practice.", "non_answer"),
        # tricky negatives MUST classify as answer
        ("I use a repeat loop to retry failed requests with exponential backoff.", "answer"),
        ("I pass the token to the middleware so every protected route checks it.", "answer"),
        ("We skip invalid requests in the handler before writing to MongoDB.", "answer"),
        ("That's all the metadata we store inside the user document in MongoDB.", "answer"),
        ("We stop the server cleanly after finishing all pending requests.", "answer"),
    ],
)
def test_classify_turn_positives_and_negatives(text: str, expected: TurnIntent) -> None:
    assert classify_turn(text) == expected
