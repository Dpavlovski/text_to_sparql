import operator
from typing import Annotated, Any, Dict, List, Literal

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """
    The state of the SPARQL Agent during execution.
    Annotated fields use operators to tell LangGraph how to update the state.
    """
    messages: Annotated[List[BaseMessage], operator.add] = Field(default_factory=list)

    attempts: int = Field(default=0, description="Number of SPARQL generations executed so far.")
    original_question: str
    language: str = Field(default="en")

    mode: Literal["zero_shot", "full"] = Field(default="full")

    ner_keywords: List[Dict[str, Any]] = Field(default_factory=list)
    detected_language: str | None = None
    candidates: str = Field(default="")
    examples: str = Field(default="")

    # One record per SPARQL generation: {index, request, sparql, reasoning, result, error, ...}.
    # `result` is the full SPARQL JSON, the single source of truth for evaluation.
    attempt_records: Annotated[List[Dict[str, Any]], operator.add] = Field(default_factory=list)
    # One record per validator call: {attempt_index, is_valid, feedback}.
    validations: Annotated[List[Dict[str, Any]], operator.add] = Field(default_factory=list)
