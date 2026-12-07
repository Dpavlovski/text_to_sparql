from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
DEFAULT_WIKIDATA_USER_AGENT = "text-to-sparql-research/1.0 (https://github.com/example/text-to-sparql)"


class Settings(BaseSettings):
    default_llm_model: str = Field(default="claude-opus-4-7")
    openai_api_key: str | None = None
    openrouter_api_key: str | None = None
    anthropic_api_key: str | None = None

    qdrant_host: str = Field(default="localhost")
    qdrant_port: int | None = Field(default=6333)

    # Relative paths are resolved against PROJECT_ROOT (see `resolve_path`).
    qald_json_path: str = Field(default="qald_10_with_mk.json")
    runs_dir: str = Field(default="results/runs")

    # Wikimedia's robot policy (https://w.wiki/4wJS) requires a User-Agent with contact info;
    # without a URL in it, aiohttp requests get HTTP 403. Set WIKIDATA_USER_AGENT in .env to
    # your own, e.g. "text-to-sparql/1.0 (https://github.com/<you>/<repo>; you@example.org)".
    wikidata_user_agent: str = Field(default=DEFAULT_WIKIDATA_USER_AGENT)
    wikidata_sparql_endpoint: str = Field(default="https://query.wikidata.org/sparql")
    wikidata_api_endpoint: str = Field(default="https://www.wikidata.org/w/api.php")

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @staticmethod
    def resolve_path(path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p


settings = Settings()
