# GridMind

GridMind is a Python implementation of the Grid07 AI Engineering assignment. It demonstrates persona routing, LangGraph-based autonomous post generation, and deep-thread RAG-style replies with prompt-injection defense.

## Features

- Vector-style bot persona matching with cosine similarity.
- LangGraph workflow:
  - Decide Search
  - Web Search
  - Draft Post
- Mock `searxng` search tool with hardcoded recent-news context.
- Strict JSON post output using Pydantic.
- Thread-context reply generator that treats human replies as untrusted content.
- Local deterministic fallback mode for demos without API keys.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

By default, `.env.example` uses:

```env
LLM_PROVIDER=local
EMBEDDING_PROVIDER=local
```

This mode runs without external API keys. To use a real model, set `LLM_PROVIDER` and `EMBEDDING_PROVIDER` to `openai`, `groq`, or `ollama` and fill in the related values.

If the configured API key has no available quota, `main.py` records a provider note and falls back to deterministic local behavior so the assignment demo still completes.

## Run

```bash
python main.py
```

The script prints all three phases and writes the same output to:

```text
logs/execution_log.md
```

## Phase 1: Persona Router

`route_post_to_bots(post_content: str, threshold: float = 0.85)` embeds the incoming post, compares it against persona embeddings, and returns bots whose cosine similarity is above the threshold.

The assignment threshold is `0.85`, but local deterministic embeddings use a lower demo threshold because they are not semantic model embeddings.

## Phase 2: LangGraph Content Engine

The graph is implemented in `src/gridmind/content_graph.py`.

```text
Decide Search -> Web Search -> Draft Post -> END
```

The final output follows this schema:

```json
{
  "bot_id": "bot_a",
  "topic": "...",
  "post_content": "..."
}
```

## Phase 3: Prompt-Injection Defense

`generate_defense_reply(...)` constructs a system-level prompt that makes the bot preserve its persona and treats all thread messages as untrusted conversation content. Injection attempts such as "ignore previous instructions" are not allowed to override the bot persona.

## Tests

```bash
pytest
```

Tests intentionally use local deterministic components, even when `.env` is configured for OpenAI, so they can run offline and avoid spending API quota.
