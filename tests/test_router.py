from __future__ import annotations

from gridmind.embeddings import HashingEmbeddings
from gridmind.router import PersonaVectorStore


def test_routes_ai_post_to_relevant_personas() -> None:
    matches = PersonaVectorStore(embeddings=HashingEmbeddings()).query(
        "OpenAI released an AI model that may automate software jobs.",
        threshold=0.18,
    )

    bot_ids = {match.bot_id for match in matches}
    assert "bot_a" in bot_ids
