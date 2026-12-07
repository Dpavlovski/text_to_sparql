from src.wikidata.results import answer_terms, answer_vars, is_empty, summarize_for_llm, to_qald_answer


def uri(q):
    return {"type": "uri", "value": f"http://www.wikidata.org/entity/{q}"}


def select(vars_, rows):
    return {"head": {"vars": vars_}, "results": {"bindings": rows}}


def test_ask_false_is_an_answer_not_empty():
    assert not is_empty({"head": {}, "boolean": False})
    assert to_qald_answer({"head": {}, "boolean": False}) == {"head": {}, "boolean": False}


def test_empty_select_and_none_are_empty():
    assert is_empty(None)
    assert is_empty(select(["x"], []))


def test_label_service_helpers_are_not_answers():
    assert answer_vars({"head": {"vars": ["person", "personLabel", "personDescription"]}}) == ["person"]
    # A var that merely ends in "Label" without a base var is a real answer.
    assert answer_vars({"head": {"vars": ["artistLabel"]}}) == ["artistLabel"]


def test_every_binding_is_kept():
    result = select(["x", "xLabel"], [
        {"x": uri("Q1"), "xLabel": {"type": "literal", "value": "one"}},
        {"x": uri("Q2"), "xLabel": {"type": "literal", "value": "two"}},
        {"x": uri("Q1"), "xLabel": {"type": "literal", "value": "one"}},
    ])
    qald = to_qald_answer(result)
    assert qald["head"]["vars"] == ["result"]
    assert [b["result"]["value"] for b in qald["results"]["bindings"]] == [
        "http://www.wikidata.org/entity/Q1", "http://www.wikidata.org/entity/Q2"]


def test_multiple_answer_vars_are_all_collected():
    result = select(["a", "b"], [{"a": uri("Q1"), "b": uri("Q2")}])
    assert len(answer_terms(result)) == 2


def test_summary_marks_truncation():
    result = select(["x"], [{"x": uri(f"Q{i}")} for i in range(30)])
    assert "10 more rows" in summarize_for_llm(result, max_rows=20)
