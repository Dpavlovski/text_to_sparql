"""
Tools exposed to the planner LLM, and the validator.

The planner only sees the `question` argument of `generate_sparql_query`. Retrieved context,
previous attempts and the model are injected by the agent (`SparqlAgentBuilder.tool_node`),
so the LLM cannot overwrite them and the tool schema stays minimal.
"""
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from loguru import logger
from pydantic import BaseModel, Field

from src.agent.prompts import validation_prompt


class GenerateSparqlInput(BaseModel):
    question: str = Field(description="The natural language question to translate (optionally clarified).")


@tool("generate_sparql_query", args_schema=GenerateSparqlInput)
async def generate_sparql(question: str) -> dict:
    """Generates a SPARQL query for the question, executes it on Wikidata and returns the results."""
    # Schema only: execution happens in SparqlAgentBuilder.tool_node, which injects context.
    raise NotImplementedError("generate_sparql_query is executed by the agent's tool node.")


class ValidationResult(BaseModel):
    reasoning: str = Field(description="One sentence explaining the verdict.")
    is_valid: bool = Field(
        description="True if the SPARQL results correctly answer the user's question, otherwise False."
    )


async def validate_results(question: str, results: str, llm: BaseChatModel) -> ValidationResult:
    """LLM-as-judge check of whether results answer the question. Fails closed (invalid) on error."""
    prompt = PromptTemplate.from_template(validation_prompt).format(question=question, results=results)
    try:
        return await llm.with_structured_output(ValidationResult).ainvoke(prompt)
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return ValidationResult(reasoning=f"Validator error: {e}", is_valid=False)
