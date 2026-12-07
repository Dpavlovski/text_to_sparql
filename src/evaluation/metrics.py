"""
QALD answer-set metrics (GERBIL QA style), with bootstrap confidence intervals.

Per question, the gold and system answers are compared as sets of normalised values.
Macro P/R/F1 average the per-question scores ("QALD macro" rules below); micro scores pool
true/false positives over all questions.

QALD per-question rules:
    gold empty,  system empty     -> P = R = F1 = 1
    gold empty,  system non-empty -> P = R = F1 = 0
    gold non-empty, system empty  -> P = 1, R = 0, F1 = 0  (no answer is not a wrong answer for P)
    otherwise                     -> standard set P/R/F1

This mirrors GERBIL's "QALD" macro measure as far as its documentation allows; upload the
exported JSON to GERBIL for the official number, and report both.
"""
import random
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

from src.wikidata.results import answer_terms

_DATE_MIDNIGHT = re.compile(r"^(-?\d{4,}-\d{2}-\d{2})T00:00:00Z?$")


def normalize_value(value: str, term_type: str | None = None) -> str:
    v = str(value).strip()
    if term_type == "uri" or v.startswith(("http://", "https://")):
        v = re.sub(r"^https://", "http://", v)
        v = v.replace("http://wikidata.org/", "http://www.wikidata.org/")
        return v
    m = _DATE_MIDNIGHT.match(v)
    if m:
        return m.group(1)
    try:
        d = Decimal(v)
        if d.is_finite():
            return format(d.normalize(), "f") if d != d.to_integral_value() else str(int(d))
    except (InvalidOperation, ValueError):
        pass
    return v


def answer_set(answer: dict[str, Any] | None) -> set[str]:
    """Normalised values of one QALD answer object (ASK -> {"true"} / {"false"})."""
    if not answer:
        return set()
    if "boolean" in answer:
        return {str(bool(answer["boolean"])).lower()}
    return {normalize_value(t["value"], t.get("type")) for t in answer_terms(answer)}


def gold_answer_set(qald_question: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for ans in qald_question.get("answers", []) or []:
        out |= answer_set(ans)
    return out


@dataclass
class QuestionScore:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def score_question(gold: set[str], system: set[str]) -> QuestionScore:
    tp = len(gold & system)
    fp = len(system) - tp
    fn = len(gold) - tp
    if not gold and not system:
        return QuestionScore(1.0, 1.0, 1.0, tp, fp, fn)
    if not gold:
        return QuestionScore(0.0, 0.0, 0.0, tp, fp, fn)
    if not system:
        return QuestionScore(1.0, 0.0, 0.0, tp, fp, fn)
    p = tp / len(system)
    r = tp / len(gold)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return QuestionScore(p, r, f1, tp, fp, fn)


def aggregate(scores: list[QuestionScore]) -> dict[str, float]:
    n = len(scores)
    if n == 0:
        return {"n": 0}
    tp = sum(s.tp for s in scores)
    fp = sum(s.fp for s in scores)
    fn = sum(s.fn for s in scores)
    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": n,
        "macro_p": sum(s.precision for s in scores) / n,
        "macro_r": sum(s.recall for s in scores) / n,
        "macro_f1": sum(s.f1 for s in scores) / n,
        # F1 of macro P and macro R: what QALD/GERBIL tables often call "Macro F1 QALD".
        "macro_f1_of_pr": _hmean(sum(s.precision for s in scores) / n, sum(s.recall for s in scores) / n),
        "micro_p": micro_p,
        "micro_r": micro_r,
        "micro_f1": _hmean(micro_p, micro_r),
        "exact_match": sum(1 for s in scores if s.f1 == 1.0) / n,
    }


def _hmean(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def bootstrap_ci(values: list[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
                 ) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (questions resampled with replacement)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(alpha / 2 * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return lo, hi


def paired_bootstrap(a: list[float], b: list[float], n_resamples: int = 10_000, seed: int = 0
                     ) -> dict[str, float]:
    """
    Paired bootstrap over questions for mean(a) - mean(b). `a` and `b` must be aligned by
    question. Returns the observed difference, its 95% CI and a two-sided p-value.
    """
    if len(a) != len(b) or not a:
        raise ValueError("Paired bootstrap needs two non-empty, aligned score lists.")
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    observed = sum(diffs) / n
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    # Shift the bootstrap distribution to the null (mean 0) and count resamples at least as extreme.
    extreme = sum(1 for s in samples if abs(s - observed) >= abs(observed))
    return {"diff": observed, "ci_low": lo, "ci_high": hi, "p_value": (extreme + 1) / (n_resamples + 1)}


def answer_type(gold_question: dict[str, Any]) -> str:
    answers = gold_question.get("answers") or [{}]
    first = answers[0] or {}
    if "boolean" in first:
        return "boolean"
    size = len(gold_answer_set(gold_question))
    return "empty" if size == 0 else "single" if size == 1 else "list"


def iter_aligned(ids: Iterable[str], per_q: dict[str, QuestionScore]) -> list[float]:
    return [per_q[i].f1 for i in ids]
