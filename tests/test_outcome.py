from src.agent.outcome import format_previous_attempts, select_final_attempt

ANSWER = {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"type": "uri", "value": "http://e/1"}}]}}
OTHER = {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"type": "uri", "value": "http://e/2"}}]}}
EMPTY = {"head": {"vars": ["x"]}, "results": {"bindings": []}}


def rec(i, result, error=None):
    return {"index": i, "sparql": f"Q{i}", "result": result, "error": error}


def test_validated_attempt_wins_over_later_answers():
    attempts = [rec(0, ANSWER), rec(1, OTHER)]
    validations = [{"attempt_index": 0, "is_valid": True}, {"attempt_index": 1, "is_valid": False}]
    assert select_final_attempt(attempts, validations)["index"] == 0


def test_last_answer_when_nothing_validated():
    attempts = [rec(0, ANSWER), rec(1, OTHER), rec(2, EMPTY)]
    assert select_final_attempt(attempts, [])["index"] == 1


def test_ask_false_counts_as_an_answer():
    attempts = [rec(0, {"head": {}, "boolean": False}), rec(1, None, error="boom")]
    assert select_final_attempt(attempts, [])["index"] == 0


def test_last_attempt_when_all_failed_and_none_when_no_attempts():
    assert select_final_attempt([rec(0, None, "e1"), rec(1, EMPTY)], [])["index"] == 1
    assert select_final_attempt([], []) is None


def test_feedback_mentions_errors_and_rejections():
    text = format_previous_attempts(
        [rec(0, None, error="Syntax Error: bad"), rec(1, ANSWER)],
        [{"attempt_index": 1, "is_valid": False, "feedback": "wrong type"}])
    assert "Syntax Error: bad" in text and "wrong type" in text and "Attempt 2" in text
