"""
Builds the few-shot pool: LC-QuAD 2.0 (question, Wikidata SPARQL) pairs in one language.

    python -m src.databases.qdrant.insert_few_shot --lang en
    python -m src.databases.qdrant.insert_few_shot --lang de   # uses lcquad_collections/lcquad2_de

English comes straight from the Hugging Face dataset; other languages come from the
machine-translated copies in `lcquad_collections/` (see src/dataset/lcquad2_0.py).
The collection name includes EMBEDDING_VERSION, so vectors from an older embedding
procedure are never queried with the new one.
"""
import argparse
import asyncio
import uuid

from loguru import logger
from qdrant_client import models
from tqdm import tqdm

from src.config.config import BenchmarkConfig, SUPPORTED_LANGUAGES
from src.config.settings import settings
from src.databases.qdrant.qdrant import QdrantDatabase
from src.llm.embeddings import VECTOR_SIZE, get_embedder

BATCH_SIZE = 256


def load_pairs(lang: str) -> list[tuple[str, str]]:
    if lang == "en":
        from datasets import concatenate_datasets, load_dataset
        ds = load_dataset("mohnish/lc_quad", trust_remote_code=True)
        dataset = concatenate_datasets([ds["train"], ds["test"]])
        question_col = "question"
    else:
        from datasets import load_from_disk
        dataset = load_from_disk(str(settings.resolve_path(f"lcquad_collections/lcquad2_{lang}")))
        question_col = f"question_{lang}"

    pairs, seen = [], set()
    for row in dataset:
        q, sparql = row.get(question_col), row.get("sparql_wikidata")
        if not q or not sparql or not str(q).strip() or (q, sparql) in seen:
            continue
        seen.add((q, sparql))
        pairs.append((str(q).strip(), sparql))
    logger.info(f"{len(pairs)} usable pairs ({len(dataset) - len(pairs)} skipped: empty or duplicate)")
    return pairs


async def build_collection(lang: str, recreate: bool):
    collection = BenchmarkConfig(lang).get_collection_name("few_shot")
    db = QdrantDatabase(host=settings.qdrant_host, port=settings.qdrant_port)
    embedder = get_embedder()
    try:
        if recreate and await db.collection_exists(collection):
            await db.client.delete_collection(collection)
        await db.create_collection(collection, vector_size=VECTOR_SIZE)

        pairs = load_pairs(lang)
        for i in tqdm(range(0, len(pairs), BATCH_SIZE), desc=f"Indexing {collection}"):
            batch = pairs[i:i + BATCH_SIZE]
            # Questions are matched against questions: symmetric, so "query:" on both sides.
            vectors = embedder.embed_batch([q for q, _ in batch], kind="query")
            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{lang}|{q}|{s}")),
                    vector=v,
                    payload={"value": q, "answer": s, "lang": lang},
                )
                for (q, s), v in zip(batch, vectors)
            ]
            await db.client.upsert(collection_name=collection, points=points, wait=True)
        logger.success(f"Collection '{collection}' ready with {len(pairs)} examples.")
    finally:
        await db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", required=True, choices=SUPPORTED_LANGUAGES)
    parser.add_argument("--recreate", action="store_true", help="Drop the collection first.")
    args = parser.parse_args()
    asyncio.run(build_collection(args.lang, args.recreate))


if __name__ == "__main__":
    main()
