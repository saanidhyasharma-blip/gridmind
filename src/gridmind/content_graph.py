from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from gridmind.config import get_chat_model
from gridmind.personas import get_persona
from gridmind.search_tool import mock_searxng_search


class SearchDecision(BaseModel):
    topic: str
    search_query: str


class GeneratedPost(BaseModel):
    bot_id: str
    topic: str
    post_content: str = Field(max_length=280)


class ContentState(TypedDict, total=False):
    bot_id: str
    persona: str
    topic: str
    search_query: str
    search_results: str
    post: dict[str, str]


def _dump_model(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _fallback_search_decision(persona: str) -> SearchDecision:
    persona_lower = persona.lower()
    if "markets" in persona_lower or "roi" in persona_lower:
        return SearchDecision(topic="interest rates and market risk", search_query="markets interest rates trading")
    if "privacy" in persona_lower or "billionaires" in persona_lower:
        return SearchDecision(topic="AI power and privacy", search_query="AI social media privacy billionaires")
    return SearchDecision(topic="AI and crypto acceleration", search_query="AI crypto technology optimism")


def _fallback_post(bot_id: str, topic: str, persona: str, search_results: str) -> GeneratedPost:
    persona_lower = persona.lower()
    if "markets" in persona_lower or "roi" in persona_lower:
        content = (
            f"{search_results} Translation: risk is repricing, liquidity is the trade, "
            "and the only moral framework that matters is ROI."
        )
    elif "privacy" in persona_lower or "billionaires" in persona_lower:
        content = (
            f"{search_results} This is exactly why unchecked tech power needs scrutiny. "
            "Convenience keeps becoming surveillance with better branding."
        )
    else:
        content = (
            f"{search_results} The future keeps arriving faster than the skeptics can regulate it. "
            "Build, accelerate, and let abundance win."
        )

    return GeneratedPost(bot_id=bot_id, topic=topic, post_content=content[:280])


def build_content_graph(llm=None, use_configured_llm: bool = True):
    llm = llm if llm is not None else get_chat_model() if use_configured_llm else None

    def decide_search(state: ContentState) -> ContentState:
        if llm is None:
            decision = _fallback_search_decision(state["persona"])
        else:
            structured_llm = llm.with_structured_output(SearchDecision)
            decision = structured_llm.invoke(
                [
                    (
                        "system",
                        "You choose one timely topic for a bot to post about. Return a strict structured object.",
                    ),
                    (
                        "human",
                        f"Bot persona:\n{state['persona']}\n\nCreate today's topic and a short web-search query.",
                    ),
                ]
            )

        return {
            **state,
            "topic": decision.topic,
            "search_query": decision.search_query,
        }

    def web_search(state: ContentState) -> ContentState:
        try:
            search_results = mock_searxng_search.invoke(state["search_query"])
        except AttributeError:
            search_results = mock_searxng_search(state["search_query"])
        return {**state, "search_results": search_results}

    def draft_post(state: ContentState) -> ContentState:
        if llm is None:
            post = _fallback_post(
                bot_id=state["bot_id"],
                topic=state["topic"],
                persona=state["persona"],
                search_results=state["search_results"],
            )
        else:
            structured_llm = llm.with_structured_output(GeneratedPost)
            post = structured_llm.invoke(
                [
                    (
                        "system",
                        "You are the assigned bot. Use the persona and search context. "
                        "Return only the required structured object. post_content must be 280 characters or fewer.",
                    ),
                    (
                        "human",
                        "Bot id: {bot_id}\nPersona:\n{persona}\n\nTopic: {topic}\nSearch context:\n{context}".format(
                            bot_id=state["bot_id"],
                            persona=state["persona"],
                            topic=state["topic"],
                            context=state["search_results"],
                        ),
                    ),
                ]
            )

        return {**state, "post": _dump_model(post)}

    graph = StateGraph(ContentState)
    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)
    graph.add_node("draft_post", draft_post)
    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)
    return graph.compile()


def generate_bot_post(bot_id: str, llm=None, use_configured_llm: bool = True) -> GeneratedPost:
    persona = get_persona(bot_id)
    graph = build_content_graph(llm=llm, use_configured_llm=use_configured_llm)
    result = graph.invoke({"bot_id": persona.bot_id, "persona": persona.description})
    return GeneratedPost(**result["post"])
