"""
Scores a run against the QALD gold standard.

    python -m src.evaluation.evaluate results/runs/en_gpt-4.1-mini_full_s0
    python -m src.evaluation.evaluate results/runs/A --compare results/runs/B

Writes into the run directory:
    metrics.json        overall + per-answer-type scores with 95% bootstrap CIs
    per_question.csv    one row per gold question (scores, outcome, attempts, tokens)
    gerbil.json         QALD JSON for upload to GERBIL QA (official numbers)
    legacy.csv          the column layout used by the Streamlit / analysis scripts

Every gold question of the run's language is scored; a question with no trace counts as
"no answer" (P=1, R=0), so an interrupted run cannot look better than a complete one.
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.dataset.qald_10 import load_qald_json
from src.evaluation.export import export_gerbil, export_legacy_csv, final_result, load_traces
from src.evaluation.metrics import (QuestionScore, aggregate, answer_set, answer_type, bootstrap_ci,
                                    gold_answer_set, paired_bootstrap, score_question)
from src.wikidata.results import is_empty


def run_language(run_dir: Path) -> str:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return cfg["run_config"]["language"]


def outcome(trace: dict[str, Any] | None) -> str:
    if trace is None:
        return "missing"
    if trace.get("status") != "ok":
        return "crashed"
    final = trace.get("final")
    if final is None:
        return "no_query"
    if final.get("result") is None:
        return "error"
    if is_empty(final["result"]):
        return "empty"
    return "answered"


def score_run(run_dir: Path, gold_path: str | None = None) -> dict[str, Any]:
    lang = run_language(run_dir)
    gold = load_qald_json(lang=lang, path=gold_path)
    traces = load_traces(run_dir)

    per_q: dict[str, QuestionScore] = {}
    rows = []
    for g in gold:
        qid = g["id"]
        trace = traces.get(qid)
        s = score_question(gold_answer_set(g), answer_set(final_result(trace)))
        per_q[qid] = s
        usage = (trace or {}).get("usage") or {}
        validations = (trace or {}).get("validations") or []
        final = (trace or {}).get("final") or {}
        rows.append({
            "id": qid, "question": g["question"], "answer_type": answer_type(g), "outcome": outcome(trace),
            "precision": round(s.precision, 4), "recall": round(s.recall, 4), "f1": round(s.f1, 4),
            "attempts": len((trace or {}).get("attempts") or []),
            "validated": any(v.get("is_valid") and v["attempt_index"] == final.get("attempt_index")
                             for v in validations),
            "llm_calls": usage.get("llm_calls"), "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"), "elapsed_s": (trace or {}).get("elapsed_s"),
            "generated_sparql": final.get("sparql") or "", "gold_sparql": g.get("ground_truth_sparql") or "",
        })

    scores = list(per_q.values())
    overall = aggregate(scores)
    overall["macro_f1_ci95"] = bootstrap_ci([s.f1 for s in scores])

    by_type = {}
    for t in ("boolean", "single", "list", "empty"):
        subset = [per_q[r["id"]] for r in rows if r["answer_type"] == t]
        if subset:
            by_type[t] = aggregate(subset)

    outcomes: dict[str, int] = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1

    n = len(rows)
    traced = [r for r in rows if r["outcome"] != "missing"]
    cost = {
        "mean_attempts": sum(r["attempts"] for r in traced) / max(1, len(traced)),
        "validated_rate": sum(1 for r in traced if r["validated"]) / max(1, len(traced)),
        "total_llm_calls": sum(r["llm_calls"] or 0 for r in traced),
        "total_input_tokens": sum(r["input_tokens"] or 0 for r in traced),
        "total_output_tokens": sum(r["output_tokens"] or 0 for r in traced),
        "mean_elapsed_s": sum(r["elapsed_s"] or 0 for r in traced) / max(1, len(traced)),
    }

    return {"run": str(run_dir), "language": lang, "n_gold": n, "n_traced": len(traced),
            "overall": overall, "by_answer_type": by_type, "outcomes": outcomes, "cost": cost,
            "_per_question": per_q, "_rows": rows, "_traces": traces}


def write_outputs(result: dict[str, Any], run_dir: Path):
    public = {k: v for k, v in result.items() if not k.startswith("_")}
    (run_dir / "metrics.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    with open(run_dir / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(result["_rows"][0].keys()))
        w.writeheader()
        w.writerows(result["_rows"])
    export_gerbil(result["_traces"], run_dir / "gerbil.json")
    export_legacy_csv(result["_traces"], run_dir / "legacy.csv")


def print_report(result: dict[str, Any]):
    o = result["overall"]
    lo, hi = o["macro_f1_ci95"]
    print(f"\n=== {result['run']}  [{result['language']}] ===")
    if result["n_traced"] < result["n_gold"]:
        print(f"!! only {result['n_traced']}/{result['n_gold']} questions have traces; the rest score as no answer")
    print(f"Macro  P {o['macro_p']:.4f}  R {o['macro_r']:.4f}  F1 {o['macro_f1']:.4f}  "
          f"(95% CI {lo:.4f}-{hi:.4f})   F1(macroP,macroR) {o['macro_f1_of_pr']:.4f}")
    print(f"Micro  P {o['micro_p']:.4f}  R {o['micro_r']:.4f}  F1 {o['micro_f1']:.4f}   "
          f"exact match {o['exact_match']:.4f}")
    print("By answer type: " + ", ".join(f"{t} (n={m['n']}) F1 {m['macro_f1']:.3f}"
                                         for t, m in result["by_answer_type"].items()))
    print("Outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(result["outcomes"].items())))
    c = result["cost"]
    print(f"Cost: {c['mean_attempts']:.2f} attempts/q, validated {c['validated_rate']:.1%}, "
          f"{c['total_llm_calls']} LLM calls, {c['total_input_tokens']:,} in / {c['total_output_tokens']:,} out tokens, "
          f"{c['mean_elapsed_s']:.1f}s/q")


def compare(a: dict[str, Any], b: dict[str, Any]):
    if a["language"] != b["language"]:
        raise SystemExit("Runs are in different languages; a paired comparison needs the same questions.")
    ids = [r["id"] for r in a["_rows"]]
    pa, pb = a["_per_question"], b["_per_question"]
    stats = paired_bootstrap([pa[i].f1 for i in ids], [pb[i].f1 for i in ids])
    wins = sum(1 for i in ids if pa[i].f1 > pb[i].f1)
    losses = sum(1 for i in ids if pa[i].f1 < pb[i].f1)
    print(f"\n=== A - B (macro F1, paired bootstrap over {len(ids)} questions) ===")
    print(f"diff {stats['diff']:+.4f}  95% CI [{stats['ci_low']:+.4f}, {stats['ci_high']:+.4f}]  "
          f"p = {stats['p_value']:.4f}   A better on {wins}, B better on {losses}, tied {len(ids) - wins - losses}")
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--compare", type=Path, help="Second run for a paired significance test (A=run_dir, B=this).")
    p.add_argument("--gold", help="Gold QALD JSON (default: settings.qald_json_path).")
    args = p.parse_args(argv)

    a = score_run(args.run_dir, args.gold)
    write_outputs(a, args.run_dir)
    print_report(a)
    if args.compare:
        b = score_run(args.compare, args.gold)
        print_report(b)
        compare(a, b)


if __name__ == "__main__":
    main()
