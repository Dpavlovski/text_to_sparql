"""
Upper bound under Wikidata drift: run every *gold* SPARQL query on today's endpoint and
score its answers against the gold answers stored in the dataset.

    python -m src.evaluation.gold_ceiling --lang en
    python -m src.evaluation.evaluate results/runs/gold_live_en

QALD-10's answers were frozen when the dataset was built; Wikidata has changed since. A
perfect system querying the live endpoint therefore cannot reach F1 = 1. Report this
number next to the system scores, so readers can tell model errors from KG drift.
"""
import argparse
import asyncio
import json
from datetime import datetime, timezone

from tqdm.asyncio import tqdm

from src.config.config import SUPPORTED_LANGUAGES
from src.config.settings import settings
from src.dataset.qald_10 import load_qald_json
from src.http_client.session import close_session
from src.wikidata.api import SparqlExecutionError, execute_sparql


async def run_gold(lang: str):
    run_dir = settings.resolve_path(settings.runs_dir) / f"gold_live_{lang}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({
        "run_config": {"language": lang, "model": "gold-sparql", "mode": "gold"},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": settings.wikidata_sparql_endpoint,
    }, indent=2), encoding="utf-8")

    items = load_qald_json(lang=lang)

    async def one(item):
        sparql = item["ground_truth_sparql"]
        trace = {"id": item["id"], "question": item["question"], "language": lang, "status": "ok",
                 "attempts": [], "validations": []}
        try:
            result = await execute_sparql(sparql)
            trace["final"] = {"attempt_index": 0, "sparql": sparql, "result": result}
        except SparqlExecutionError as e:
            trace["final"] = {"attempt_index": 0, "sparql": sparql, "result": None}
            trace["error"] = str(e)
        return trace

    try:
        traces = await tqdm.gather(*(one(it) for it in items), desc="gold queries")
    finally:
        await close_session()

    with open(run_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"Wrote {len(traces)} traces to {run_dir}. Now run:\n  python -m src.evaluation.evaluate {run_dir}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", default="en", choices=SUPPORTED_LANGUAGES,
                   help="Only affects which questions are included; gold queries are language-independent.")
    args = p.parse_args(argv)
    asyncio.run(run_gold(args.lang))


if __name__ == "__main__":
    main()
