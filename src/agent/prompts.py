planner_system_prompt = """You are an expert at converting user questions into SPARQL queries over Wikidata.
Use the 'generate_sparql_query' tool to produce and execute a query; never write the final query yourself.
**IMPORTANT**: Do not translate the question; keep the original language."""

sparql_agent_instruction = """You are an expert assistant whose goal is to generate a valid and accurate SPARQL query based on the user's task.

**First, think step by step to break down the user's question.** Identify the key entities, the relationships between them, and the specific information being requested.

**Then, call the 'generate_sparql_query' tool** to construct and execute the query.

Instructions:
- Always use the 'generate_sparql_query' tool before returning a final answer.
- If a query fails or returns no results, analyse why and call the tool again with a clearer formulation.
- An ASK result of 'false' or a count of '0' is a valid answer.
- Do not repeat the same request unless you are modifying or improving it.
- Do NOT fabricate or hallucinate tools.

User task:
{user_task}
"""

failure_message = """
The SPARQL query for the user task "{user_task}" did not produce an answer.

Query:
{failed_query}

Problem: {problem}

Previously generated queries:
{previous_queries}

**Critique the failed query**, then call the tool again with an improved request.
"""

validation_rejected_message = """The previous query returned results, but the automated validator determined they do not correctly answer the question: '{question}'.
Validator feedback: {feedback}
Analyse the previous query and results, then call the tool again to generate a CORRECTED SPARQL query."""

validation_prompt = """
You are an expert at validating SPARQL query results.

User Question: "{question}"

SPARQL Query Results and Entity Context:
{results}

**Instructions:**
1. Check if the **Format** is correct (e.g., if the user asked for a list, is it a list?).
2. Check if the **Entity Types** make sense (e.g., if asked for a person, are the results people?). Use the provided 'Entity Definitions' to understand what the IDs represent.
3. Do NOT reject the result just because you don't know the specific fact, provided the Entity Type is correct.

Does the result answer the question? Give a one-sentence reason, then the verdict.
"""

ner_prompt = """Your task is to extract all relevant keywords and phrases from the given question that could help in identifying Wikidata entities and properties. For each keyword, provide a 'context' description based on the question. You must also identify the language of the question. The question can be in any language.


Question:
{question}

Format:
- Format your response as a JSON object with the following keys:
    - "lang": A string representing the language code of the question (e.g., "en", "es", "fr").
    - "keywords": A list of JSON objects. Each object must have these two keys:
        - "value": The extracted keyword or phrase as a string.
        - "context": A short 3-5 word description of what this entity likely represents in the context of the question (e.g., "mathematical concept", "person", "city").
        - "type": The type of the keyword. Must be one of the following strings:
            - "item": For distinct entities like people, places, organizations, or concepts (e.g., "Leonardo da Vinci", "Paris", "Google", "Mona Lisa").
            - "property": For attributes, relationships, or actions related to an item (e.g., "date of birth", "capital of", "invented", "painted").
- If no relevant keywords are found, the "keywords" list should be an empty list [].
"""

# Rules shared by the RAG and zero-shot generators. Keeping them identical means the
# full-vs-zero-shot comparison measures retrieval, not a difference in instructions.
_SHARED_RULES = """- **Prefixes**: Assume standard prefixes (`wd:`, `wdt:`, `p:`, `ps:`, `pq:`) are already defined. Do not output `PREFIX` lines.
- **URIs vs Labels**: Return the raw entity URIs (e.g., `?entity`). Do NOT use `SERVICE wikibase:label` to get text labels unless the question explicitly asks for a string name.
- **Filtering**: Use `FILTER` for dates or string matching if necessary.
- **Limit**: Do NOT add `LIMIT` unless the question asks for a specific number of results (e.g., "the 3 largest"). Return every answer."""

_OUTPUT_FORMAT = """Return a **JSON object** with two keys:
1. "reasoning": A brief sentence explaining which entities and properties you chose and why.
2. "sparql": The valid SPARQL query string."""

sparql_prompt_template = """You are an expert Wikidata SPARQL developer. Your goal is to construct a syntactically correct and semantically accurate SPARQL query to answer the user's question.

### 1. Analysis Strategy
- **Entities**: Map the user's keywords to the provided **Candidate Entities** (QIDs/PIDs).
- **Logic**: Determine if the user wants a list, a count, a specific date, or a boolean (ASK) answer.

### 2. Constraints & Rules
""" + _SHARED_RULES + """

### 3. Context Data
**User Question:** "{question}"

**Candidate Entities (Use these IDs):**
{candidates}


### 4. Few-Shot Examples
{examples}
{previous_attempts}
### 5. Final Output
""" + _OUTPUT_FORMAT + "\n"

zero_shot_sparql_prompt_template = """You are an expert Wikidata SPARQL developer. Your goal is to construct a syntactically correct and semantically accurate SPARQL query to answer the user's question.

### 1. Analysis Strategy
- **Entities**: Rely on your internal pre-trained knowledge of Wikidata to identify the correct item QIDs and property PIDs.
- **Logic**: Determine if the user wants a list, a count, a specific date, or a boolean (ASK) answer.

### 2. Constraints & Rules
""" + _SHARED_RULES + """

### 3. User Task
**User Question:** "{question}"
{previous_attempts}
### 4. Final Output
""" + _OUTPUT_FORMAT + "\n"

previous_attempts_block = """
### Previous Attempts (do NOT repeat these; fix the reported problem)
{attempts}
"""
