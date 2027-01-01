import pytest

from app.interview.intents import TurnIntent, classify_turn, is_bare_repeat, is_no_like, is_yes_like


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
        ("sorry i didn't hear you", "repeat_request"),
        ("i didn't hear you well", "repeat_request"),
        ("i couldn't hear you", "repeat_request"),
        ("i can't hear you", "repeat_request"),
        ("i didn't catch that", "repeat_request"),
        ("i didn't get that", "repeat_request"),
        ("could you please repeat", "repeat_request"),
        ("can you please repeat that", "repeat_request"),
        ("can you repeat the question", "repeat_request"),
        ("what was the question", "repeat_request"),
        ("what did you say", "repeat_request"),
        ("your voice is breaking", "repeat_request"),
        ("you are cutting out", "repeat_request"),
        ("audio is not clear", "repeat_request"),
        ("can you speak louder", "repeat_request"),
        ("can you speak slowly", "repeat_request"),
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
        # finish_request (strict explicit interview ending only)
        ("end the interview", "finish_request"),
        ("stop the interview", "finish_request"),
        ("finish the interview", "finish_request"),
        ("i want to end", "finish_request"),
        ("i want to stop", "finish_request"),
        ("i'd like to stop", "finish_request"),
        ("i would like to end", "finish_request"),
        ("let's end here", "finish_request"),
        ("let's end this", "finish_request"),
        ("let's stop here", "finish_request"),
        ("let's stop this", "finish_request"),
        ("i quit", "finish_request"),
        ("i want to leave", "finish_request"),
        # dont_know (English + Indian-English phrasings)
        ("I don't know.", "dont_know"),
        ("I do not know", "dont_know"),
        ("no idea", "dont_know"),
        ("not sure", "dont_know"),
        ("I'm not sure", "dont_know"),
        ("I am not sure", "dont_know"),
        ("no clue", "dont_know"),
        ("I forgot", "dont_know"),
        ("I don't remember", "dont_know"),
        ("I can't recall", "dont_know"),
        ("I don't recall", "dont_know"),
        ("I haven't worked on that", "dont_know"),
        ("I haven't worked on this", "dont_know"),
        ("I have not worked on that", "dont_know"),
        ("I didn't work on that", "dont_know"),
        ("not aware", "dont_know"),
        ("I'm not aware", "dont_know"),
        ("I don't have idea", "dont_know"),
        ("I don't have much idea", "dont_know"),
        ("not very familiar", "dont_know"),
        ("not familiar with that", "dont_know"),
        ("I never used that", "dont_know"),
        ("I never did that", "dont_know"),
        ("I never implemented that", "dont_know"),
        ("my teammate did that", "dont_know"),
        ("someone else did that", "dont_know"),
        ("I didn't implement that", "dont_know"),
        ("I didn't implement this", "dont_know"),
        ("can't say", "dont_know"),
        # thinking
        ("let me think", "thinking"),
        ("give me a second", "thinking"),
        ("hold on", "thinking"),
        ("let me recall", "thinking"),
        ("let me remember", "thinking"),
        ("just a moment", "thinking"),
        # ack_only (including fillers and standalone answer_closed phrases)
        ("umm", "ack_only"),
        ("hmm", "ack_only"),
        ("uh", "ack_only"),
        ("", "ack_only"),
        ("yes", "ack_only"),
        ("no", "ack_only"),
        ("yeah", "ack_only"),
        ("okay", "ack_only"),
        ("ok", "ack_only"),
        ("right", "ack_only"),
        ("sure", "ack_only"),
        ("maybe", "ack_only"),
        ("not really", "ack_only"),
        ("i am done", "ack_only"),
        ("i'm done", "ack_only"),
        ("that's all", "ack_only"),
        ("that's it", "ack_only"),
        ("that's all i know", "ack_only"),
        ("nothing more", "ack_only"),
        ("done", "ack_only"),
        # short substantive technical answers MUST be answer (not ack/dont_know)
        ("authcontroller.js handles the logic", "answer"),
        ("it uses JWT", "answer"),
        # hedged answer with real content MUST be answer
        ("i think it checks the token but i'm not sure about the rest", "answer"),
        # tricky negatives MUST classify as answer
        ("I use a repeat loop to retry failed requests with exponential backoff.", "answer"),
        ("I repeat the loop until the queue is empty.", "answer"),
        ("I pass the token to the middleware so every protected route checks it.", "answer"),
        ("We skip invalid requests in the handler before writing to MongoDB.", "answer"),
        ("That's all the metadata we store inside the user document in MongoDB.", "answer"),
        ("We stop the server cleanly after finishing all pending requests.", "answer"),
        ("i didn't get the token from the cookie", "answer"),
        ("we repeat the request on failure", "answer"),
        ("sorry for the delay in the response", "answer"),
    ],
)
def test_classify_turn_positives_and_negatives(text: str, expected: TurnIntent) -> None:
    assert classify_turn(text).intent == expected


def test_classify_turn_flags() -> None:
    thin_tech = classify_turn("authcontroller.js handles the logic")
    assert thin_tech.intent == "answer"
    assert thin_tech.thin is True
    assert thin_tech.technical is True
    assert thin_tech.answer_closed is False

    hedged = classify_turn("i think it checks the token but i'm not sure about the rest")
    assert hedged.intent == "answer"
    assert hedged.hedged is True

    closed_only = classify_turn("I am done")
    assert closed_only.intent == "ack_only"
    assert closed_only.answer_closed is True

    closed_answer = classify_turn(
        "Express routes call authMiddleware to verify JWT and save tasks. That's all I know."
    )
    assert closed_answer.intent == "answer"
    assert closed_answer.answer_closed is True
    assert closed_answer.technical is True

    assert is_yes_like("yes end it") is True
    assert is_yes_like("yeah") is True
    assert is_yes_like("sure") is True
    assert is_yes_like("go ahead") is True
    assert is_yes_like("no continue") is False

    assert is_no_like("no, continue") is True
    assert is_no_like("not yet") is True
    assert is_no_like("keep going") is True
    assert is_no_like("yes") is False

    assert is_bare_repeat("sorry") is True
    assert is_bare_repeat("what?") is True
    assert is_bare_repeat("huh") is True
    assert is_bare_repeat("sorry for the delay in response") is False
