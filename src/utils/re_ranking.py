from typing import Any, Dict, List

import numpy as np

from src.llm.embeddings import embed_passages, embed_query


def rerank_candidates(
        target_query: str,
        candidates: List[Dict[str, Any]],
        threshold: float = 0.85
) -> List[Dict[str, Any]]:
    """
    Scores Wikidata search candidates (label + description, as passages) against the mention
    and its context (as a query). Keeps those at or above `threshold`, best first; if none
    pass, keeps the single best one.
    """
    if not candidates or not target_query:
        return candidates

    target = np.asarray(embed_query(target_query))
    cand_texts = [f"{c.get('label', '')} {c.get('description', '') or ''}".strip() for c in candidates]
    cand_vecs = np.asarray(embed_passages(cand_texts))
    scores = cand_vecs @ target  # vectors are L2-normalised

    for c, s in zip(candidates, scores):
        c['_score'] = float(s)

    filtered = [c for c in candidates if c['_score'] >= threshold]
    if not filtered:
        return [candidates[int(np.argmax(scores))]]
    return sorted(filtered, key=lambda c: c['_score'], reverse=True)
