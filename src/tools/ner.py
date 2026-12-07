from typing import List, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from src.agent.prompts import ner_prompt


class Keyword(BaseModel):
    value: str = Field(description="The extracted keyword or phrase.")
    type: Literal["item", "property"] = Field(description="The type of the keyword.")
    context: str = Field(
        description="A short 3-5 word description of what this entity likely represents in the context of the question (e.g., 'mathematical concept', 'person', 'city')."
    )


class NERResponse(BaseModel):
    keywords: List[Keyword] = Field(description="A list of extracted keywords.")
    lang: str = Field(description="The language code.")


async def get_ner_result(question: str, llm: BaseChatModel) -> NERResponse:
    """Extracts entity/property mentions with the given model (the run's model, not a global default)."""
    structured_llm = llm.with_structured_output(NERResponse)
    return await structured_llm.ainvoke(ner_prompt.format(question=question))
