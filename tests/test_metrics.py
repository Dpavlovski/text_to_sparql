import pytest

from src.evaluation.metrics import (aggregate, answer_set, bootstrap_ci, normalize_value, paired_bootstrap,
                                    score_question)


@pytest.mark.parametrize("raw,expected", [
    ("https://www.wikidata.org/entity/Q5", "http://www.wikidata.org/entity/Q5"),
    ("http://wikidata.org/entity/Q5", "http://www.wikidata.org/entity/Q5"),
    ("1955-10-28T00:00:00Z", "1955-10-28"),
    ("3.0", "3"),
    ("1.50", "1.5"),
    ("Berlin", "Berlin"),
])
def test_normalize_value(raw, expected):
    assert normalize_value(raw) == expected


def test_qald_rules():
    assert score_question(set(), set()).f1 == 1.0
    s = score_question(set(), {"x"})
    assert (s.precision, s.recall, s.f1) == (0.0, 0.0, 0.0)
    s = score_question({"x"}, set())
    assert (s.precision, s.recall, s.f1) == (1.0, 0.0, 0.0)
    s = score_question({"a", "b"}, {"a", "c", "d"})
    assert s.precision == pytest.approx(1 / 3) and s.recall == pytest.approx(0.5)


def test_boolean_answers_compare_by_value():
    assert answer_set({"head": {}, "boolean": False}) == {"false"}
    assert score_question(answer_set({"boolean": True}), answer_set({"boolean": False})).f1 == 0.0
    assert score_question(answer_set({"boolean": False}), answer_set({"boolean": False})).f1 == 1.0


def test_aggregate_macro_and_micro():
    scores = [score_question({"a"}, {"a"}), score_question({"a", "b"}, {"c"})]
    agg = aggregate(scores)
    assert agg["macro_f1"] == pytest.approx(0.5)
    assert agg["micro_p"] == pytest.approx(0.5)
    assert agg["exact_match"] == pytest.approx(0.5)


def test_bootstrap_ci_brackets_the_mean():
    values = [0.0, 1.0] * 50
    lo, hi = bootstrap_ci(values)
    assert lo < 0.5 < hi


def test_paired_bootstrap_identical_runs_show_no_difference():
    a = [0.0, 1.0, 0.5, 1.0] * 25
    stats = paired_bootstrap(a, list(a))
    assert stats["diff"] == 0.0 and stats["p_value"] > 0.9


def test_paired_bootstrap_detects_a_clear_win():
    stats = paired_bootstrap([1.0] * 80 + [0.0] * 20, [0.0] * 80 + [1.0] * 20)
    assert stats["diff"] == pytest.approx(0.6) and stats["p_value"] < 0.01
