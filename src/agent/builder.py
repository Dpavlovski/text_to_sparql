import time
from typing import Any, Dict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.constants import END, START
from langgraph.graph.state import CompiledStateGraph, StateGraph
from loguru import logger

from src.agent.outcome import format_previous_attempts
from src.agent.prompts import failure_message, planner_system_prompt, validation_rejected_message
from src.agent.state import AgentState
from src.config.run_config import RunConfig
from src.config.settings import settings
from src.databases.qdrant.qdrant import QdrantDatabase
from src.databases.qdrant.search_embeddings import fetch_similar_qa_pairs, get_candidates
from src.tools.graph_context import enrich_candidates
from src.tools.ner import get_ner_result
from src.tools.sparql import get_sparql_query
from src.tools.tools import generate_sparql, validate_results
from src.utils.extract_qids import extract_all_qids
from src.utils.format_candidates_clean import format_candidates_clean
from src.wikidata.api import get_labels
from src.wikidata.results import is_empty, summarize_for_llm

# Node names (the Streamlit UI listens for these).
RETRIEVER, LLM, TOOLS, VALIDATOR = "retriever", "llm", "tool_executor", "validator"

VALIDATOR_MAX_ROWS = 20


class SparqlAgentBuilder:
    """
    Builds the Text-to-SPARQL LangGraph agent.

        START -> [retriever] -> llm -> tool_executor -> validator -> END
                                ^          |               |
                                +--retry---+-----retry-----+

    - retriever runs once per question (skipped when the config disables all retrieval);
    - each `generate_sparql_query` call is one attempt, capped by `config.max_attempts`;
    - a failed, empty or rejected attempt goes back to the planner, and the generator sees
      every previous query with its outcome;
    - the first answer accepted by the validator ends the run (without a validator: the first
      non-empty answer).
    """

    def __init__(self, llm_service: BaseChatModel, qdrant_service: QdrantDatabase | None,
                 config: RunConfig | None = None):
        self.config = config or RunConfig(model=settings.default_llm_model)
        self.llm = llm_service
        self.qdrant_service = qdrant_service
        self.tools = [generate_sparql]
        self.llm_with_tools = self.llm.bind_tools(self.tools)

    # ------------------------------------------------------------------ nodes

    async def retrieval_node(self, state: AgentState) -> Dict[str, Any]:
        """Entity linking (NER -> Wikidata search -> rerank -> graph context) and few-shot retrieval."""
        cfg = self.config
        question = state.original_question
        update: Dict[str, Any] = {}

        if cfg.use_entity_linking:
            keywords: list[dict] = []
            try:
                ner = await get_ner_result(question, self.llm)
                keywords = [k.model_dump() for k in ner.keywords]
                update["detected_language"] = ner.lang
            except Exception:
                logger.exception("NER extraction failed; continuing without entity candidates")

            candidates_map = await get_candidates(
                keywords,
                lang=state.language,  # the benchmark language is known; don't depend on NER guessing it
                threshold=cfg.entity_rerank_threshold,
                per_mention=cfg.entity_candidates_per_mention,
            )
            if cfg.use_graph_context:
                await enrich_candidates(candidates_map)
            update["ner_keywords"] = keywords
            update["candidates"] = format_candidates_clean(candidates_map)

        if cfg.use_few_shot:
            update["examples"] = await fetch_similar_qa_pairs(
                question,
                collection_name=cfg.few_shot_collection(),
                qdrant_db=self.qdrant_service,
                top_k=cfg.few_shot_top_k,
                score_threshold=cfg.few_shot_score_threshold,
            )

        return update

    async def llm_node(self, state: AgentState) -> Dict[str, Any]:
        """The planner decides whether (and how) to call the SPARQL tool."""
        messages = [SystemMessage(content=planner_system_prompt)] + state.messages
        try:
            response = await self.llm_with_tools.ainvoke(messages)
        except Exception as e:
            logger.exception("Planner LLM call failed")
            response = AIMessage(content=f"LLM call failed: {e}")
        return {"messages": [response]}

    async def tool_node(self, state: AgentState) -> Dict[str, Any]:
        """Executes the planner's tool calls. Every tool call gets a ToolMessage reply."""
        cfg = self.config
        last_message = state.messages[-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []

        attempt_index = state.attempts
        new_records: list[dict] = []
        replies: list[ToolMessage] = []

        for tool_call in tool_calls:
            if tool_call["name"] != generate_sparql.name:
                replies.append(ToolMessage(
                    content=f"Unknown tool '{tool_call['name']}'. Only '{generate_sparql.name}' is available.",
                    tool_call_id=tool_call["id"]))
                continue
            if attempt_index >= cfg.max_attempts:
                replies.append(ToolMessage(content="Attempt budget exhausted; no query was run.",
                                           tool_call_id=tool_call["id"]))
                continue

            request = (tool_call.get("args") or {}).get("question") or state.original_question
            previous = format_previous_attempts(state.attempt_records + new_records, state.validations)

            start = time.monotonic()
            output = await get_sparql_query(
                question=request,
                examples=state.examples,
                candidates=state.candidates,
                llm=self.llm,
                use_retrieval=cfg.uses_retrieval,
                previous_attempts=previous,
                max_rows=cfg.max_result_rows,
            )
            record = {"index": attempt_index, "request": request, **output,
                      "elapsed_s": round(time.monotonic() - start, 2)}
            attempt_index += 1
            new_records.append(record)
            replies.append(ToolMessage(content=self._tool_reply(record, state, new_records),
                                       tool_call_id=tool_call["id"]))
            logger.info(f"Attempt {record['index'] + 1}: "
                        f"{'error' if record['error'] else 'empty' if is_empty(record['result']) else 'answer'}")

        return {"messages": replies, "attempts": attempt_index, "attempt_records": new_records}

    async def validation_node(self, state: AgentState) -> Dict[str, Any]:
        """LLM-as-judge check of the latest non-empty result."""
        record = state.attempt_records[-1]
        result = record["result"]

        shown = summarize_for_llm(result, max_rows=VALIDATOR_MAX_ROWS)
        context = ""
        ids = sorted(extract_all_qids(_first_rows(result, VALIDATOR_MAX_ROWS)))
        if ids:
            try:
                labels = await get_labels(ids, state.language)
                if labels:
                    context = "\n\n**Entity Definitions (Context for Validator):**\n" + "\n".join(
                        f"- {qid}: '{label}'" for qid, label in labels.items())
            except Exception as e:
                logger.warning(f"Label lookup for validator failed: {e}")

        verdict = await validate_results(
            question=state.original_question,
            results=f"Results:\n{shown}{context}",
            llm=self.llm,
        )
        validation = {"attempt_index": record["index"], "is_valid": verdict.is_valid, "feedback": verdict.reasoning}
        update: Dict[str, Any] = {"validations": [validation]}

        if verdict.is_valid:
            logger.success("Validator accepted the result")
        else:
            logger.warning(f"Validator rejected the result: {verdict.reasoning}")
            update["messages"] = [HumanMessage(content=validation_rejected_message.format(
                question=state.original_question, feedback=verdict.reasoning))]
        return update

    # ---------------------------------------------------------------- routing

    def route_start(self, state: AgentState) -> str:
        return RETRIEVER if self.config.uses_retrieval else LLM

    def route_after_llm(self, state: AgentState) -> str:
        last = state.messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return TOOLS
        return END

    def route_after_tools(self, state: AgentState) -> str:
        record = state.attempt_records[-1] if state.attempt_records else None
        already_judged = record is not None and any(
            v["attempt_index"] == record["index"] for v in state.validations)

        if record and record.get("error") is None and not is_empty(record.get("result")) and not already_judged:
            return VALIDATOR if self.config.use_validator else END
        if state.attempts >= self.config.max_attempts:
            logger.warning("Max attempts reached")
            return END
        return LLM

    def route_after_validator(self, state: AgentState) -> str:
        if state.validations and state.validations[-1]["is_valid"]:
            return END
        if state.attempts >= self.config.max_attempts:
            logger.warning("Max attempts reached after validator rejection")
            return END
        return LLM

    # ---------------------------------------------------------------- helpers

    def _tool_reply(self, record: dict, state: AgentState, new_records: list[dict]) -> str:
        if record["error"] is None and not is_empty(record["result"]):
            return f"Query:\n{record['sparql']}\n\nResults:\n{summarize_for_llm(record['result'])}"
        problem = record["error"] or "The query executed but returned no results."
        all_queries = [r.get("sparql") or "(none)" for r in state.attempt_records + new_records]
        return failure_message.format(
            user_task=state.original_question,
            failed_query=record.get("sparql") or "(none)",
            problem=problem,
            previous_queries="\n\n".join(all_queries),
        )

    def compile(self) -> CompiledStateGraph:
        workflow = StateGraph(AgentState)
        workflow.add_node(RETRIEVER, self.retrieval_node)
        workflow.add_node(LLM, self.llm_node)
        workflow.add_node(TOOLS, self.tool_node)
        workflow.add_node(VALIDATOR, self.validation_node)

        workflow.add_conditional_edges(START, self.route_start, {RETRIEVER: RETRIEVER, LLM: LLM})
        workflow.add_edge(RETRIEVER, LLM)
        workflow.add_conditional_edges(LLM, self.route_after_llm, {TOOLS: TOOLS, END: END})
        workflow.add_conditional_edges(TOOLS, self.route_after_tools, {VALIDATOR: VALIDATOR, LLM: LLM, END: END})
        workflow.add_conditional_edges(VALIDATOR, self.route_after_validator, {LLM: LLM, END: END})
        return workflow.compile()


def _first_rows(result: dict | None, n: int) -> dict | None:
    if not result or "boolean" in result:
        return result
    return {"head": result.get("head", {}), "results": {"bindings": result["results"]["bindings"][:n]}}
