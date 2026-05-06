from __future__ import annotations

from dataclasses import dataclass

from gridmind.config import get_embeddings
from gridmind.embeddings import cosine_similarity
from gridmind.personas import BotPersona, PERSONAS


@dataclass(frozen=True)
class RouteMatch:
    bot_id: str
    name: str
    similarity: float
    persona: str


class PersonaVectorStore:
    def __init__(self, embeddings=None, personas: dict[str, BotPersona] | None = None) -> None:
        self.embeddings = embeddings or get_embeddings()
        self.personas = personas or PERSONAS
        self._vectors = {
            bot_id: self.embeddings.embed_query(persona.description)
            for bot_id, persona in self.personas.items()
        }

    def query(self, post_content: str, threshold: float = 0.85) -> list[RouteMatch]:
        post_vector = self.embeddings.embed_query(post_content)
        matches: list[RouteMatch] = []

        for bot_id, persona_vector in self._vectors.items():
            persona = self.personas[bot_id]
            similarity = cosine_similarity(post_vector, persona_vector)
            if similarity > threshold:
                matches.append(
                    RouteMatch(
                        bot_id=persona.bot_id,
                        name=persona.name,
                        similarity=round(similarity, 4),
                        persona=persona.description,
                    )
                )

        return sorted(matches, key=lambda match: match.similarity, reverse=True)


def route_post_to_bots(post_content: str, threshold: float = 0.85) -> list[RouteMatch]:
    store = PersonaVectorStore()
    return store.query(post_content=post_content, threshold=threshold)
