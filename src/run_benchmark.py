"""
Runs the agent over a QALD benchmark and writes one JSON trace per question.

    python -m src.run_benchmark --model gpt-4.1-mini --lang en
    python -m src.run_benchmark --model claude-opus-4-7 --lang en --mode zero_shot --seed 1
    python -m src.run_benchmark --model gpt-4.1-mini --lang de --no-validator --run-name de_gpt_noval

Output, in results/runs/<run-name>/:
    config.json    the RunConfig plus git commit, timestamp and library versions
    traces.jsonl   one line per question: every attempt with its full SPARQL JSON result,
                   validator verdicts, the final answer, token usage and timing

Runs are resumable: questions that already have a successful trace are skipped. A run
directory is tied to one config; reusing it with different settings is refused.
Evaluate with `python -m src.evaluation.evaluate results/runs/<run-name>`.
"""
import argparse
import asyncio
import json
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from loguru import logger
from tqdm.asyncio import tqdm

from src.agent.builder import SparqlAgentBuilder
from src.agent.outcome import select_final_attempt
from src.agent.prompts import sparql_agent_instruction
from src.config.config import SUPPORTED_LANGUAGES
from src.config.run_config import RunConfig
from src.config.settings import settings, PROJECT_ROOT
from src.databases.qdrant.qdrant import QdrantDatabase
from src.dataset.qald_10 import load_qald_json
from src.http_client.session import close_session
from src.llm.llm_provider import LLMProvider
from src.llm.usage import UsageTracker
from src.wikidata.api import execute_sparql
from src.wikidata.prefixes import ensure_prefixes

TRACKED_PACKAGES = ["langchain-core", "langgraph", "langchain-openai", "langchain-anthropic", "transformers", "torch"]


# ------------------------------------------------------------------ one question

async def answer_question(agent, item: dict[str, Any], cfg: RunConfig) -> dict[str, Any]:
    initial_state = {
        "messages": [HumanMessage(content=sparql_agent_instruction.format(user_task=item["question"]))],
        "original_question": item["question"],
        "language": cfg.language,
        "mode": cfg.mode,
    }
    tracker = UsageTracker()
    start = time.monotonic()
    trace: dict[str, Any] = {"id": item["id"], "question": item["question"], "language": cfg.language}

    try:
        state = await agent.ainvoke(initial_state, config={"callbacks": [tracker], "recursion_limit": 100})
        attempts = state.get("attempt_records", [])
        validations = state.get("validations", [])
        final = select_final_attempt(attempts, validations)
        last_msg = state["messages"][-1] if state.get("messages") else None
        trace.update({
            "status": "ok",
            "error": None,
            "ner_keywords": state.get("ner_keywords", []),
            "detected_language": state.get("detected_language"),
            "candidates": state.get("candidates", ""),
            "examples": state.get("examples", ""),
            "attempts": attempts,
            "validations": validations,
            "final": None if final is None else {
                "attempt_index": final["index"], "sparql": final.get("sparql"), "result": final.get("result"),
            },
            "planner_last_message": getattr(last_msg, "content", None) if last_msg else None,
        })
    except Exception as e:
        logger.exception(f"Question {item['id']} failed")
        trace.update({"status": "error", "error": f"{type(e).__name__}: {e}", "attempts": [], "validations": [],
                      "final": None})

    trace["usage"] = tracker.as_dict()
    trace["elapsed_s"] = round(time.monotonic() - start, 2)
    return trace


# ------------------------------------------------------------------ run bookkeeping

def _git_state() -> dict[str, Any]:
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except OSError:
        return {"commit": None, "dirty": None}


def _versions() -> dict[str, str | None]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def prepare_run_dir(run_dir: Path, cfg: RunConfig, force: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.json"
    current = cfg.model_dump()
    if cfg_path.exists():
        previous = json.loads(cfg_path.read_text(encoding="utf-8"))["run_config"]
        if previous != current and not force:
            raise SystemExit(f"{run_dir} was created with a different config:\n  old: {previous}\n  new: {current}\n"
                             f"Use another --run-name, or --force to overwrite the config.")
        if previous == current:
            return
    meta = {"run_config": current, "git": _git_state(), "versions": _versions(),
            "created_at": datetime.now(timezone.utc).isoformat(), "dataset": str(settings.qald_json_path)}
    cfg_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if meta["git"].get("dirty"):
        logger.warning("Working tree has uncommitted changes; the recorded commit does not fully describe this run.")


def completed_ids(traces_path: Path) -> set[str]:
    done: dict[str, str] = {}
    if traces_path.exists():
        with open(traces_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    done[str(t["id"])] = t.get("status")
    return {i for i, status in done.items() if status == "ok"}


async def preflight(llm, cfg: RunConfig, qdrant: QdrantDatabase):
    """Fail in seconds, not after 394 broken questions."""
    await llm.ainvoke("Reply with the single word: OK")
    await execute_sparql(ensure_prefixes("ASK { wd:Q42 wdt:P31 wd:Q5 }"))
    if cfg.use_few_shot and not await qdrant.collection_exists(cfg.few_shot_collection()):
        raise SystemExit(f"Few-shot collection '{cfg.few_shot_collection()}' is missing. Build it with\n"
                         f"  python -m src.databases.qdrant.insert_few_shot --lang {cfg.language}\n"
                         f"or run with --no-few-shot.")
    logger.success("Preflight passed (LLM, SPARQL endpoint, vector store)")


async def run(cfg: RunConfig, run_dir: Path, limit: int | None, ids: list[str] | None,
              concurrency: int, force: bool):
    prepare_run_dir(run_dir, cfg, force)
    traces_path = run_dir / "traces.jsonl"

    items = load_qald_json(lang=cfg.language)
    if ids:
        wanted = set(ids)
        items = [it for it in items if it["id"] in wanted]
    if limit:
        items = items[:limit]
    done = completed_ids(traces_path)
    todo = [it for it in items if it["id"] not in done]
    logger.info(f"{len(items)} questions selected, {len(items) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    qdrant = QdrantDatabase(host=settings.qdrant_host, port=settings.qdrant_port)
    try:
        llm = LLMProvider.get_model(cfg.model, temperature=cfg.temperature, max_tokens=cfg.max_tokens, seed=cfg.seed)
        await preflight(llm, cfg, qdrant)
        agent = SparqlAgentBuilder(llm_service=llm, qdrant_service=qdrant, config=cfg).compile()

        semaphore = asyncio.Semaphore(concurrency)
        write_lock = asyncio.Lock()

        async def worker(item):
            async with semaphore:
                trace = await answer_question(agent, item, cfg)
            async with write_lock:
                with open(traces_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(trace, ensure_ascii=False) + "\n")

        await tqdm.gather(*(worker(it) for it in todo), desc=run_dir.name)
        logger.success(f"Finished. Traces: {traces_path}")
    finally:
        await qdrant.close()
        await close_session()


def parse_args(argv=None) -> tuple[RunConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=settings.default_llm_model)
    p.add_argument("--lang", default="en", choices=SUPPORTED_LANGUAGES)
    p.add_argument("--mode", default="full", choices=["full", "zero_shot"])
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--no-validator", action="store_true")
    p.add_argument("--no-entity-linking", action="store_true")
    p.add_argument("--no-graph-context", action="store_true")
    p.add_argument("--no-few-shot", action="store_true")
    p.add_argument("--temperature", default="0.0", help="A number, or 'none' for the provider default.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", help="Defaults to <lang>_<model>_<mode>_s<seed>.")
    p.add_argument("--limit", type=int, help="Only the first N questions (smoke tests).")
    p.add_argument("--ids", nargs="+", help="Only these QALD question ids.")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--force", action="store_true", help="Allow a changed config in an existing run dir.")
    args = p.parse_args(argv)

    cfg = RunConfig(
        model=args.model, language=args.lang, mode=args.mode, max_attempts=args.max_attempts,
        use_validator=not args.no_validator, use_entity_linking=not args.no_entity_linking,
        use_graph_context=not args.no_graph_context, use_few_shot=not args.no_few_shot,
        temperature=None if args.temperature.lower() == "none" else float(args.temperature), seed=args.seed,
    )
    return cfg, args


def main(argv=None):
    cfg, args = parse_args(argv)
    run_name = args.run_name or f"{cfg.language}_{cfg.model.replace('/', '-')}_{cfg.mode}_s{cfg.seed}"
    run_dir = settings.resolve_path(settings.runs_dir) / run_name
    asyncio.run(run(cfg, run_dir, args.limit, args.ids, args.concurrency, args.force))


if __name__ == "__main__":
    main()
