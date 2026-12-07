# Text-to-SPARQL Project

A system that translates natural language questions into SPARQL queries and evaluates them against the QALD (Question
Answering over Linked Data) dataset. The project integrates LLMs (via LangChain and LangGraph), vector databases (
Qdrant), and Wikidata to provide accurate SPARQL generation and entity/relation linking.

## Features

- **Multi-step SPARQL Generation**: Uses a LangGraph-based agent to rephrase questions, extract entities/relations, and
  generate queries.
- **Entity and Relation Linking**: Identifies entities and relations using NER and links them to Wikidata items and
  properties using vector search.
- **QALD Dataset Support**: Built-in support for QALD-10 benchmarks (English, Chinese, German, Russian, etc.).
- **Vector Database Integration**: Uses Qdrant for storing and searching Wikidata labels and descriptions.
- **Streamlit Dashboard**: Interactive UI for testing the agent, analyzing outputs, and viewing benchmarks.
- **Evaluation Pipeline**: Compares generated SPARQL results with ground truth to assess correctness.
- **Dockerized Infrastructure**: Easily deployable with Docker and Docker Compose.

## Tech Stack

- **Language**: Python 3.13+
- **Frameworks**: LangChain, LangGraph, Streamlit
- **Package Manager**: Poetry
- **Databases**:
  - **Qdrant**: Vector database for entity/relation linking.
- **External APIs**: Wikidata SPARQL Endpoint, OpenRouter/OpenAI/Ollama for LLMs.

## Requirements

- Python 3.13+
- [Poetry](https://python-poetry.org/docs/#installation)
- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/)

## Setup

### 1. Environment Variables

Create a `.env` file in the root directory based on the following template (see `.env` for examples):

```env
# LLM Configuration
CHAT_MODEL=openai # or ollama, openrouter
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-4.1-mini

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Other APIs
=OPENROUTER_API_KEY=your_openrouter_key
```

### 2. Installation

```bash
# Install dependencies
poetry install
```

### 3. Run Infrastructure

```bash
# Start Qdrant and the application using Docker Compose
docker-compose up -d
```

## Usage

### Streamlit Dashboard

The main interface for the project is a Streamlit app:

```bash
poetry run streamlit run src/streamlit/app.py
```

This provides:

- **Chat Agent**: Interactive natural language to SPARQL interface.
- **Output Analysis**: Tools for analyzing generated queries.
- **Benchmarks**: Visualization of performance on datasets.

### Running Benchmarks

Each run is described by one config and writes one JSON trace per question to
`results/runs/<run-name>/` (`config.json` records the settings, git commit and library versions).
Runs resume where they stopped.

```bash
# Full agent (entity linking + graph context + few-shot + validator, up to 5 attempts)
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en

# Zero-shot baseline, a second seed, and single-component ablations
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --mode zero_shot
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --seed 1
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --no-validator
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --no-graph-context
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --no-few-shot
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --max-attempts 1

# Smoke test on a few questions
poetry run python -m src.run_benchmark --model gpt-4.1-mini --lang en --limit 5 --run-name smoke
```

All providers run at temperature 0 unless `--temperature` is given. Set `WIKIDATA_USER_AGENT`
in `.env` to a User-Agent with your contact URL: Wikimedia's robot policy returns HTTP 403 otherwise.

### Evaluation

```bash
# QALD macro/micro P/R/F1 with 95% bootstrap CIs, per answer type, outcomes and token cost.
# Also writes gerbil.json (upload to GERBIL QA for official numbers) and per_question.csv.
poetry run python -m src.evaluation.evaluate results/runs/en_gpt-4.1-mini_full_s0

# Paired bootstrap significance test between two runs on the same questions
poetry run python -m src.evaluation.evaluate results/runs/A --compare results/runs/B

# Upper bound under Wikidata drift: gold queries on today's endpoint vs. the frozen gold answers
poetry run python -m src.evaluation.gold_ceiling --lang en
poetry run python -m src.evaluation.evaluate results/runs/gold_live_en
```

### Few-shot index

Few-shot examples come from LC-QuAD 2.0, embedded with multilingual-e5-small (mean pooling,
`query:` prefix). The collection name carries the embedding version, so it must be rebuilt
after the Phase 1 embedding fix:

```bash
poetry run python -m src.databases.qdrant.insert_few_shot --lang en
poetry run python -m src.databases.qdrant.insert_few_shot --lang de   # from lcquad_collections/
```

### Tests

```bash
poetry run pytest
```

### Reproducing the ISWC 2026 submission

The code that produced the submitted numbers is tagged `iswc-2026-submission`. Its GERBIL
export had known bugs (ASK answers exported as `true`, list answers cut to one entity); see
the git history after that tag.

## Project Structure

- `src/`
  - `agent/`: LangGraph agent definition, prompts, and state management.
  - `databases/`: Qdrant interaction logic.
  - `dataset/`: Parsers for QALD and LC-QuAD datasets.
  - `llm/`: LLM provider wrappers and embedding logic.
  - `streamlit/`: Streamlit multipage application.
  - `tools/`: Tools used by the SPARQL agent (NER, SPARQL execution, etc.).
  - `wikidata/`: Wikidata API clients and dump processing scripts.
- `results/`: Benchmark outputs, analysis files, and GERBIL evaluation results.
- `qdrant_storage/`: Local storage for Qdrant data.

## Scripts

- `src/run_benchmark.py`: Runs a benchmark (one config, one trace per question).
- `src/evaluation/`: Metrics, GERBIL export, gold upper bound.
- `src/databases/qdrant/insert_few_shot.py`: Builds the few-shot index.
- `src/wikidata/dump_processing/preprocess_dump.py`: Scripts for processing Wikidata JSON dumps.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **QALD Dataset**: [https://qald.aksw.org/](https://qald.aksw.org/)
- **Wikidata**: [https://www.wikidata.org/](https://www.wikidata.org/)
- **LangChain/LangGraph**: [https://www.langchain.com/](https://www.langchain.com/)

# Agentic Text-to-SPARQL - Supplemental Material

This repository contains the source code, datasets, and execution logs for the paper submitted to ISWC 2026.

## GERBIL QA Evaluation Links

To ensure full reproducibility, below are the official GERBIL Experiment IDs for our evaluations (as reported in Table
1):

| Model           | Language     | Pipeline   | GERBIL Experiment ID                                         |
|-----------------|--------------|------------|--------------------------------------------------------------|
| GPT-4.1-mini    | German (DE)  | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080016 |
| Nemotron-3-nano | German (DE)  | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080017 |
| GPT-4.1-mini    | English (EN) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080021 |
| Nemotron-3-nano | English (EN) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080019 |
| Claude-opus-4-7 | English (EN) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080020 |
| Claude-opus-4-7 | English (EN) | Zero-Shot  | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080022 |
| GPT-4.1-mini    | Russian (RU) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080025 |
| Nemotron-3-nano | Russian (RU) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080026 |
| GPT-4.1-mini    | Chinese (ZH) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080030 |
| Nemotron-3-nano | Chinese (ZH) | Full Agent | https://gerbil-qa.aksw.org/gerbil/experiment?id=202605080028 |

## CSV Execution Traces

The folder `results/` contains the full execution traces, including the generated SPARQL queries, JSON payloads, and
LLM-as-a-Judge semantic evaluations.