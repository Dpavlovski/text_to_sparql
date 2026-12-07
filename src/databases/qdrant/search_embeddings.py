import asyncio
from typing import Any, Dict, List

from loguru import logger

from src.databases.qdrant.qdrant import QdrantDatabase
from src.llm.embeddings import embed_query
from src.utils.format_examples import format_qa_sparql_examples
from src.utils.re_ranking import rerank_candidates
from src.wikidata.api import search_wikidata


class FewShotCollectionMissing(RuntimeError):
    pass


async def fetch_similar_qa_pairs(question: str, collection_name: str, qdrant_db: QdrantDatabase,
                                 top_k: int = 5, score_threshold: float = 0.2) -> str:
    """
    Retrieves the most similar (question, SPARQL) pairs as few-shot examples.
    Raises if the collection is missing, so a run can never silently lose its few-shot component.
    """
    if qdrant_db is None or not await qdrant_db.collection_exists(collection_name):
        raise FewShotCollectionMissing(
            f"Few-shot collection '{collection_name}' not found. Build it with "
            f"`python -m src.databases.qdrant.insert_few_shot --lang <lang>`, or run with --no-few-shot.")

    examples = await qdrant_db.search_embeddings(
        vector=embed_query(question),
        score_threshold=score_threshold,
        top_k=top_k,
        collection_name=collection_name,
    )
    return format_qa_sparql_examples(examples)


async def get_candidates(
        keywords: List[Dict[str, Any]],
        lang: str,
        threshold: float = 0.85,
        per_mention: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Links each NER mention to Wikidata items/properties: wbsearchentities, then local semantic
    reranking against "mention + context" to resolve homonyms.
    """
    valid = [k for k in keywords or [] if isinstance(k, dict) and k.get('value')]
    if not valid:
        return {}

    searches = await asyncio.gather(*[
        search_wikidata(keyword=k['value'], type=k.get('type', 'item'), lang=lang) for k in valid
    ])

    candidates_map: Dict[str, List[Dict[str, Any]]] = {}
    for k, raw in zip(valid, searches):
        query_text = f"{k.get('value', '')} {k.get('context', '')}".strip()
        try:
            ranked = rerank_candidates(query_text, raw, threshold=threshold)
        except Exception:
            logger.exception(f"Reranking failed for '{k['value']}'; keeping search order")
            ranked = raw
        candidates_map[k['value']] = [
            {"id": c.get('id'), "label": c.get('label', 'N/A'), "description": c.get('description', '')}
            for c in ranked[:per_mention]
        ]
    return candidates_map
