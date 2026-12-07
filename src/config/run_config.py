"""
Experiment configuration.

Every benchmark run is fully described by one `RunConfig`. It is written next to the
traces (`config.json`) so each number in a paper can be traced back to exact settings.
The ablation switches let each pipeline component be turned off on its own while
everything else stays fixed.
"""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.config.config import SupportedLanguage

Mode = Literal["full", "zero_shot"]


class RunConfig(BaseModel):
    model: str
    language: SupportedLanguage = "en"
    mode: Mode = "full"

    # --- Agent loop ---
    max_attempts: int = Field(default=5, ge=1, description="Max SPARQL generations per question.")
    use_validator: bool = Field(default=True, description="Run the LLM result validator after non-empty results.")

    # --- Retrieval ablations (all forced off in zero_shot mode) ---
    use_entity_linking: bool = True
    use_graph_context: bool = True
    use_few_shot: bool = True

    # --- Retrieval hyperparameters (tune on a dev split, never on test) ---
    entity_rerank_threshold: float = 0.85
    entity_candidates_per_mention: int = 5
    few_shot_top_k: int = 5
    few_shot_score_threshold: float = 0.2

    # --- Sampling ---
    temperature: float | None = Field(default=0.0, description="Same for every provider; None = provider default.")
    max_tokens: int = 4096
    seed: int = Field(default=0, description="Run index for repeated runs; recorded, and passed where supported.")

    # --- Execution ---
    max_result_rows: int = Field(default=10_000, description="Safety cap on rows kept from the endpoint.")

    @model_validator(mode="after")
    def _zero_shot_disables_retrieval(self) -> "RunConfig":
        if self.mode == "zero_shot":
            self.use_entity_linking = False
            self.use_graph_context = False
            self.use_few_shot = False
        if not self.use_entity_linking:
            # Graph context is built from linked entities; it cannot exist without them.
            self.use_graph_context = False
        return self

    @property
    def uses_retrieval(self) -> bool:
        return self.use_entity_linking or self.use_few_shot

    def few_shot_collection(self) -> str:
        from src.config.config import BenchmarkConfig
        return BenchmarkConfig(self.language).get_collection_name("few_shot")
