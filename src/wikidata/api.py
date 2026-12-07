import asyncio
import time
from typing import Any, Dict, List

import aiohttp
import requests
from loguru import logger

from src.config.settings import DEFAULT_WIKIDATA_USER_AGENT, settings
from src.http_client.session import get_session
from src.wikidata.results import SparqlJson

ID_CHUNK_SIZE = 50  # API limit for wbgetentities


class SparqlExecutionError(Exception):
    """The endpoint rejected or failed the query. The message is safe to show to the LLM."""


class _RateLimiter:
    """Minimum spacing between requests to one service (Wikimedia's etiquette for bots)."""

    def __init__(self, min_delay: float):
        self.min_delay = min_delay
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def wait(self):
        async with self._lock:
            elapsed = time.monotonic() - self._last
            if elapsed < self.min_delay:
                await asyncio.sleep(self.min_delay - elapsed)
            self._last = time.monotonic()


_api_limiter = _RateLimiter(1.0)
_sparql_limiter = _RateLimiter(1.0)


_warned_default_ua = False


def _headers(accept: str = "application/json") -> dict:
    global _warned_default_ua
    if settings.wikidata_user_agent == DEFAULT_WIKIDATA_USER_AGENT and not _warned_default_ua:
        logger.warning("Using the placeholder Wikidata User-Agent; set WIKIDATA_USER_AGENT in .env to your contact.")
        _warned_default_ua = True
    return {"User-Agent": settings.wikidata_user_agent, "Accept": accept}


async def fetch_wikidata(params: dict, retries: int = 3) -> dict | None:
    """GET the Wikidata action API. Returns parsed JSON, or None after repeated failure."""
    session = await get_session()
    delay = 2.0

    for attempt in range(retries):
        await _api_limiter.wait()
        try:
            async with session.get(
                    settings.wikidata_api_endpoint,
                    params=params,
                    headers=_headers(),
                    timeout=aiohttp.ClientTimeout(total=20),
            ) as response:
                if response.status == 429 or response.status >= 500:
                    wait = float(response.headers.get("Retry-After", delay))
                    logger.warning(f"Wikidata API HTTP {response.status}; retrying in {wait:.0f}s")
                    await asyncio.sleep(wait)
                    delay *= 2
                    continue
                response.raise_for_status()
                return await response.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.warning(f"Wikidata API error (attempt {attempt + 1}/{retries}): {e}")
            await asyncio.sleep(delay)
            delay *= 2
    logger.error(f"Wikidata API failed after {retries} attempts: {params.get('action')}")
    return None


async def search_wikidata(keyword: str, type: str, lang: str, limit: int = 5) -> list:
    """Searches Wikidata entities (items or properties) by label/alias via wbsearchentities."""
    params = {
        "action": "wbsearchentities",
        "search": keyword,
        "type": type,
        "language": lang,
        "uselang": lang,
        "format": "json",
        "limit": limit,
    }
    data = await fetch_wikidata(params)
    if data and "search" in data:
        return data["search"]
    logger.debug(f"No Wikidata search results for '{keyword}' ({type}, {lang})")
    return []


async def execute_sparql(query: str, max_rows: int = 10_000, retries: int = 3) -> SparqlJson:
    """
    Runs a query on the Wikidata endpoint and returns the full SPARQL JSON result.

    Raises SparqlExecutionError with the endpoint's message on failure, so the caller can
    feed the real error back to the generator. Rows beyond `max_rows` are dropped and the
    result is marked with `"truncated": true`.
    """
    session = await get_session()
    delay = 5.0
    last_error = "unknown error"

    for attempt in range(retries):
        await _sparql_limiter.wait()
        try:
            async with session.post(
                    settings.wikidata_sparql_endpoint,
                    data={"query": query},
                    headers=_headers("application/sparql-results+json"),
                    timeout=aiohttp.ClientTimeout(total=75),  # server-side limit is 60s
            ) as response:
                if response.status == 403:
                    raise SparqlExecutionError(_forbidden_message(await response.text()))
                if response.status == 400:
                    body = await response.text()
                    raise SparqlExecutionError(f"Endpoint rejected the query (HTTP 400): {_first_error_line(body)}")

                if response.status == 500:
                    body = await response.text()
                    if "TimeoutException" in body:
                        raise SparqlExecutionError("Query timed out on the endpoint (60s limit); simplify it.")
                    last_error = f"HTTP 500: {_first_error_line(body)}"
                elif response.status in (429, 502, 503, 504):
                    last_error = f"HTTP {response.status}"
                    wait = float(response.headers.get("Retry-After", delay))
                    logger.warning(f"SPARQL endpoint {last_error}; retrying in {wait:.0f}s")
                    await asyncio.sleep(wait)
                    delay *= 2
                    continue
                else:
                    response.raise_for_status()
                    data = await response.json(content_type=None)
                    return _cap_rows(data, max_rows)

        except SparqlExecutionError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            last_error = f"{type(e).__name__}: {e}"
            logger.warning(f"SPARQL request error (attempt {attempt + 1}/{retries}): {last_error}")

        await asyncio.sleep(delay)
        delay *= 2

    raise SparqlExecutionError(f"Endpoint unavailable after {retries} attempts ({last_error}).")


def _cap_rows(data: SparqlJson, max_rows: int) -> SparqlJson:
    if "boolean" in data:
        return {"head": data.get("head", {}), "boolean": bool(data["boolean"])}
    bindings = data.get("results", {}).get("bindings", [])
    out: SparqlJson = {"head": data.get("head", {"vars": []}), "results": {"bindings": bindings[:max_rows]}}
    if len(bindings) > max_rows:
        out["truncated"] = True
        logger.warning(f"Result truncated from {len(bindings)} to {max_rows} rows")
    return out


def _forbidden_message(body: str) -> str:
    return (f"HTTP 403 from Wikidata ({body.strip()[:120]}). Its robot policy requires a User-Agent with "
            f"contact info: set WIKIDATA_USER_AGENT in .env (current: '{settings.wikidata_user_agent}').")


def _first_error_line(body: str) -> str:
    """WDQS returns a Java stack trace; the first meaningful line names the problem."""
    for line in body.splitlines():
        line = line.strip()
        if line and not line.startswith("at "):
            return line[:400]
    return body[:400]


async def execute_sparql_query(query: str) -> Any:
    """
    Legacy convenience wrapper: list of bindings for SELECT, bool for ASK, None on failure.
    Used for auxiliary lookups (e.g. graph context), never for answers that get evaluated.
    """
    try:
        data = await execute_sparql(query)
    except SparqlExecutionError as e:
        logger.warning(f"Auxiliary SPARQL query failed: {e}")
        return None
    if "boolean" in data:
        return data["boolean"]
    return data["results"]["bindings"]


def get_wikidata_labels(entity_ids: List[str], language: str = 'en') -> Dict[str, str]:
    """
    Fetches labels for Wikidata IDs (e.g. 'Q42', 'P31') in one language, 50 IDs per request.
    IDs without a label in that language are omitted. Synchronous (used by offline scripts).
    """
    if not entity_ids:
        return {}

    results: Dict[str, str] = {}
    for i in range(0, len(entity_ids), ID_CHUNK_SIZE):
        id_chunk = entity_ids[i:i + ID_CHUNK_SIZE]
        params = {
            'action': 'wbgetentities',
            'ids': '|'.join(id_chunk),
            'props': 'labels',
            'languages': language,
            'format': 'json',
        }
        try:
            response = requests.get(settings.wikidata_api_endpoint, params=params, headers=_headers(), timeout=15)
            response.raise_for_status()
            for entity_id, entity_data in response.json().get('entities', {}).items():
                label_data = entity_data.get('labels', {}).get(language)
                if label_data:
                    results[entity_id] = label_data['value']
        except requests.exceptions.RequestException as e:
            logger.warning(f"Label lookup failed for {len(id_chunk)} IDs: {e}")
    return results


async def get_labels(entity_ids: List[str], language: str) -> Dict[str, str]:
    """Async labels in `language`, falling back to English for IDs that have none."""
    ids = list(dict.fromkeys(entity_ids))
    labels = await asyncio.to_thread(get_wikidata_labels, ids, language)
    missing = [i for i in ids if i not in labels]
    if missing and language != "en":
        labels.update(await asyncio.to_thread(get_wikidata_labels, missing, "en"))
    return labels
