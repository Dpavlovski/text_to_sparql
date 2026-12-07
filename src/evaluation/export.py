"""Converts run traces to the QALD JSON that GERBIL QA accepts, and to the legacy analysis CSV."""
import csv
import json
from pathlib import Path
from typing import Any

from src.wikidata.results import answer_terms, is_boolean, to_qald_answer


def load_traces(run_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Latest trace per question id (a resumed run may contain earlier failed lines)."""
    traces: dict[str, dict[str, Any]] = {}
    with open(Path(run_dir) / "traces.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                traces[str(t["id"])] = t
    return traces


def final_result(trace: dict[str, Any] | None) -> dict[str, Any] | None:
    final = (trace or {}).get("final") or {}
    return final.get("result")


def trace_to_qald_question(trace: dict[str, Any]) -> dict[str, Any]:
    final = trace.get("final") or {}
    result = final.get("result")
    answers = [to_qald_answer(result)] if result is not None else []
    return {
        "id": trace["id"],
        "question": [{"language": trace.get("language", "en"), "string": trace["question"]}],
        "query": {"sparql": final.get("sparql")},
        "answers": answers,
    }


def export_gerbil(traces: dict[str, dict[str, Any]], out_path: str | Path, dataset_id: str = "qald-10") -> Path:
    data = {"dataset": {"id": dataset_id},
            "questions": [trace_to_qald_question(t) for _, t in sorted(traces.items(), key=lambda kv: _id_key(kv[0]))]}
    out_path = Path(out_path)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


LEGACY_CSV_HEADER = ["id", "original_question", "rephrased_question", "ner", "candidates", "examples",
                     "generated_query", "result", "time", "attempts", "validated"]


def export_legacy_csv(traces: dict[str, dict[str, Any]], out_path: str | Path) -> Path:
    """One row per question in the column layout the Streamlit/analysis scripts read.
    `result` holds answer values joined by ", " (the separator those scripts split on)."""
    out_path = Path(out_path)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEGACY_CSV_HEADER)
        w.writeheader()
        for qid, t in sorted(traces.items(), key=lambda kv: _id_key(kv[0])):
            final = t.get("final") or {}
            attempts = t.get("attempts") or []
            chosen = next((a for a in attempts if a["index"] == final.get("attempt_index")), {})
            result = final.get("result")
            if result is None:
                result_str = ""
            elif is_boolean(result):
                result_str = str(result["boolean"]).lower()
            else:
                result_str = ", ".join(term["value"] for term in answer_terms(result))
            w.writerow({
                "id": qid,
                "original_question": t["question"],
                "rephrased_question": chosen.get("request", ""),
                "ner": ", ".join(f"{k.get('value')} {k.get('context')} ({k.get('type')})"
                                 for k in t.get("ner_keywords") or []),
                "candidates": t.get("candidates", ""),
                "examples": t.get("examples", ""),
                "generated_query": final.get("sparql") or "",
                "result": result_str,
                "time": t.get("elapsed_s"),
                "attempts": len(attempts),
                "validated": any(v.get("is_valid") and v["attempt_index"] == final.get("attempt_index")
                                 for v in t.get("validations") or []),
            })
    return out_path


def _id_key(qid: str):
    return (0, int(qid)) if qid.isdigit() else (1, qid)
