from typing import Any, Dict

from langchain_core.language_models import BaseChatModel
from loguru import logger
from pydantic import BaseModel, Field
from rdflib.plugins.sparql import prepareQuery

from src.agent.prompts import sparql_prompt_template, zero_shot_sparql_prompt_template, previous_attempts_block
from src.wikidata.api import execute_sparql, SparqlExecutionError
from src.wikidata.prefixes import ensure_prefixes


class SparqlGenerationResponse(BaseModel):
    reasoning: str = Field(description="Brief explanation of the logic and entities chosen.")
    sparql: str = Field(description="The valid SPARQL query without markdown formatting.")


def validate_sparql(query: str):
    """Validates syntax using rdflib."""
    try:
        prepareQuery(query)
        return True, "Query is valid."
    except Exception as e:
        return False, f"Syntax Error: {e}"


def strip_code_fences(query: str) -> str:
    q = query.strip()
    if q.startswith("```"):
        q = q.split("\n", 1)[1] if "\n" in q else ""
        if q.rstrip().endswith("```"):
            q = q.rstrip()[:-3]
    return q.strip()


def build_generation_prompt(question: str, candidates: str, examples: str, previous_attempts: str,
                            use_retrieval: bool) -> str:
    attempts_section = previous_attempts_block.format(attempts=previous_attempts) if previous_attempts else ""
    if not use_retrieval:
        return zero_shot_sparql_prompt_template.format(question=question, previous_attempts=attempts_section)
    return sparql_prompt_template.format(
        question=question,
        candidates=candidates or "No candidates found.",
        examples=examples or "No few-shot examples available.",
        previous_attempts=attempts_section,
    )


async def get_sparql_query(
        question: str,
        examples: str,
        candidates: str,
        llm: BaseChatModel,
        use_retrieval: bool,
        previous_attempts: str = "",
        max_rows: int = 10_000,
) -> Dict[str, Any]:
    """
    Generates a query, checks its syntax and executes it.

    Returns {"sparql", "reasoning", "result", "error", "is_valid_syntax", "prompt_kind"}, where
    `result` is the full SPARQL JSON (or None) and `error` explains any failure.
    """
    prompt = build_generation_prompt(question, candidates, examples, previous_attempts, use_retrieval)
    prompt_kind = "rag" if use_retrieval else "zero_shot"
    structured_llm = llm.with_structured_output(SparqlGenerationResponse, method="json_mode", include_raw=True)

    try:
        response = await structured_llm.ainvoke(prompt)
        generation: SparqlGenerationResponse | None = response['parsed']
        if not generation:
            raise ValueError(f"LLM output could not be parsed: {response.get('parsing_error')}")
    except Exception as e:
        logger.error(f"LLM SPARQL generation error: {e}")
        return {"sparql": "", "reasoning": "", "result": None, "is_valid_syntax": False,
                "error": f"Generation failed: {e}", "prompt_kind": prompt_kind}

    final_query = ensure_prefixes(strip_code_fences(generation.sparql))
    is_valid, validation_msg = validate_sparql(final_query)
    result, error = None, None

    if is_valid:
        try:
            result = await execute_sparql(final_query, max_rows=max_rows)
        except SparqlExecutionError as e:
            error = str(e)
            logger.warning(f"Execution failed: {error}")
    else:
        error = validation_msg
        logger.warning(f"Generated SPARQL syntax is INVALID: {validation_msg}")

    return {
        "sparql": final_query,
        "reasoning": generation.reasoning,
        "result": result,
        "is_valid_syntax": is_valid,
        "error": error,
        "prompt_kind": prompt_kind,
    }
