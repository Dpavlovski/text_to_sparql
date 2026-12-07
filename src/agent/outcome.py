"""Pure functions over attempt records: choosing the final answer and summarising past attempts."""
from typing import Any

from src.wikidata.results import is_empty, row_count

Record = dict[str, Any]


def _has_answer(record: Record) -> bool:
    return record.get("error") is None and not is_empty(record.get("result"))


def select_final_attempt(attempts: list[Record], validations: list[Record]) -> Record | None:
    """
    The answer the system commits to, decided only from information available at run time:

    1. the last attempt the validator accepted;
    2. otherwise the last attempt that returned an answer (non-empty, no error);
    3. otherwise the last attempt;
    4. None if the agent never generated a query.
    """
    if not attempts:
        return None
    accepted = {v["attempt_index"] for v in validations if v.get("is_valid")}
    for rec in reversed(attempts):
        if rec["index"] in accepted:
            return rec
    for rec in reversed(attempts):
        if _has_answer(rec):
            return rec
    return attempts[-1]


def describe_outcome(record: Record, validations: list[Record]) -> str:
    if record.get("error"):
        return f"failed: {record['error']}"
    if is_empty(record.get("result")):
        return "executed but returned no results"
    verdict = next((v for v in validations if v["attempt_index"] == record["index"]), None)
    rows = row_count(record["result"])
    base = "returned a boolean" if rows == 0 else f"returned {rows} rows"
    if verdict and not verdict.get("is_valid"):
        return f"{base}, but the validator rejected it: {verdict.get('feedback', '')}"
    return base


def format_previous_attempts(attempts: list[Record], validations: list[Record], keep_last: int = 4) -> str:
    """Feedback block for the generator, so a retry can see what went wrong and why."""
    lines = []
    for rec in attempts[-keep_last:]:
        lines.append(
            f"Attempt {rec['index'] + 1}:\n```sparql\n{rec.get('sparql') or '(no query)'}\n```\n"
            f"Outcome: {describe_outcome(rec, validations)}"
        )
    return "\n\n".join(lines)
