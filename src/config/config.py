from typing import Literal, get_args

SupportedLanguage = Literal["en", "mk", "zh", "de", "ru"]
SUPPORTED_LANGUAGES: tuple[str, ...] = get_args(SupportedLanguage)

# Bump when the embedding procedure changes, so stale vectors are never mixed with new ones.
# "e5mp" = multilingual-e5-small, mean pooling, "query: " prefix, L2-normalised.
EMBEDDING_VERSION = "e5mp"


class BenchmarkConfig:
    """
    Centralized configuration for language-specific resources.
    """

    _COLLECTION_TEMPLATES = {
        "few_shot": "lcquad2_0_{lang}_" + EMBEDDING_VERSION,
    }

    def __init__(self, language: SupportedLanguage = "en"):
        self.validate_language(language)
        self.language = language

    @staticmethod
    def validate_language(lang: str):
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Language '{lang}' is not supported. Supported: {list(SUPPORTED_LANGUAGES)}")

    def get_collection_name(self, resource_type: str) -> str:
        """Dynamically generates collection names based on language."""
        template = self._COLLECTION_TEMPLATES.get(resource_type)
        if not template:
            raise ValueError(f"Unknown resource type: {resource_type}")
        return template.format(lang=self.language)
