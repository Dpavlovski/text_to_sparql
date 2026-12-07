"""
Helpers for SPARQL 1.1 JSON results.

A result is kept in the standard W3C shape end to end (endpoint -> agent -> trace -> GERBIL
export), so answers are never flattened into strings:

    SELECT: {"head": {"vars": [...]}, "results": {"bindings": [{var: {"type", "value", ...}}]}}
    ASK:    {"head": {}, "boolean": true | false}
"""
import json
from typing import Any

SparqlJson = dict[str, Any]

# Auxiliary variables created by the Wikidata label service (?xLabel, ?xDescription, ?xAltLabel).
_LABEL_SERVICE_SUFFIXES = ("Label", "Description", "AltLabel")


def is_boolean(result: SparqlJson | None) -> bool:
    return isinstance(result, dict) and "boolean" in result


def is_empty(result: SparqlJson | None) -> bool:
    """True when there is no answer. An ASK result is never empty: `false` is an answer."""
    if result is None:
        return True
    if is_boolean(result):
        return False
    return not result.get("results", {}).get("bindings")


def answer_vars(result: SparqlJson) -> list[str]:
    """
    Projected variables that carry the answer.

    Label-service companions (?xLabel next to ?x) are display helpers, not answers: counting
    them would add a literal false positive for every entity answer.
    """
    head_vars = list(result.get("head", {}).get("vars", []))
    if not head_vars:
        # Some endpoints omit head.vars; fall back to the variables seen in the bindings.
        seen: dict[str, None] = {}
        for b in result.get("results", {}).get("bindings", []):
            for v in b:
                seen.setdefault(v, None)
        head_vars = list(seen)

    var_set = set(head_vars)
    kept = []
    for v in head_vars:
        is_helper = any(v.endswith(s) and v[: -len(s)] in var_set for s in _LABEL_SERVICE_SUFFIXES)
        if not is_helper:
            kept.append(v)
    return kept or head_vars


def answer_terms(result: SparqlJson | None) -> list[dict[str, Any]]:
    """All RDF terms bound to answer variables, de-duplicated, in order."""
    if result is None or is_boolean(result):
        return []
    vars_ = answer_vars(result)
    seen = set()
    terms = []
    for binding in result.get("results", {}).get("bindings", []):
        for v in vars_:
            term = binding.get(v)
            if not term or "value" not in term:
                continue
            key = (term.get("type"), term["value"], term.get("datatype"), term.get("xml:lang"))
            if key not in seen:
                seen.add(key)
                terms.append(term)
    return terms


def to_qald_answer(result: SparqlJson | None) -> dict[str, Any]:
    """
    One QALD/GERBIL answer object. All answer terms go under the single variable `result`,
    the convention used by the QALD-10 gold standard.
    """
    if is_boolean(result):
        return {"head": {}, "boolean": bool(result["boolean"])}
    bindings = [{"result": dict(term)} for term in answer_terms(result)]
    return {"head": {"vars": ["result"]}, "results": {"bindings": bindings}}


def row_count(result: SparqlJson | None) -> int:
    if result is None or is_boolean(result):
        return 0
    return len(result.get("results", {}).get("bindings", []))


def summarize_for_llm(result: SparqlJson | None, max_rows: int = 20) -> str:
    """Compact rendering for prompts. Display only: it never feeds evaluation."""
    if result is None:
        return "(no result)"
    if is_boolean(result):
        return f"ASK result: {str(result['boolean']).lower()}"
    vars_ = result.get("head", {}).get("vars", [])
    bindings = result.get("results", {}).get("bindings", [])
    rows = [{v: b[v]["value"] for v in vars_ if v in b} for b in bindings[:max_rows]]
    text = json.dumps(rows, ensure_ascii=False, indent=1)
    if len(bindings) > max_rows:
        text += f"\n... ({len(bindings) - max_rows} more rows, {len(bindings)} total)"
    return text
