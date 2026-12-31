"""End-to-end graph tests with a fake model and search tool — no API keys or network."""

from __future__ import annotations

import importlib

import pytest
from agent.config import DEFAULT_MODEL, model_id
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

KNOWN = {"PERSON": ["Margaret Okafor", "James Obi"], "NHS": ["485 777 3456"]}
NOTE = "Pt Margaret Okafor (NHS 485 777 3456). GP: Dr James Obi. Admitted with acute exacerbation of COPD."


class FakeModel(BaseChatModel):
    """Calls the search tool once, then replies with Gemini-style content blocks."""

    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        if len(self.seen) == 1:
            call = {"name": "search", "args": {"query": "NICE COPD discharge"}, "id": "call_1"}
            reply = AIMessage(content="", tool_calls=[call])
        else:
            human = next(m.content for m in messages if isinstance(m, HumanMessage))
            gp = human.split("GP: Dr ")[1].split(".")[0]  # the surrogate the model was shown
            reply = AIMessage(
                content=[
                    {"type": "thinking", "thinking": "internal reasoning", "signature": "c2ln"},
                    {
                        "type": "text",
                        "text": f"The patient had COPD. GP {gp} to review [DATE_X].",
                        "extras": {"signature": "c2ln"},
                    },
                ]
            )
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def run(monkeypatch):
    model = FakeModel(seen=[])
    queries: list[str] = []

    @tool
    def search(query: str) -> str:
        """Search public guidance."""
        queries.append(query)
        return "NICE NG115 guidance"

    # agent.graph builds a graph at import time, which needs keys to be present (never used).
    monkeypatch.setenv("GOOGLE_API_KEY", "placeholder")
    monkeypatch.setenv("TAVILY_API_KEY", "placeholder")
    graph_mod = importlib.import_module("agent.graph")
    monkeypatch.setattr(graph_mod, "init_chat_model", lambda *_a, **_k: model)
    monkeypatch.setattr(graph_mod, "TavilySearch", lambda **_k: search)
    state = graph_mod.build_graph(known=KNOWN).invoke({"messages": [HumanMessage(content=NOTE)]})
    return state, model, queries


def test_tool_round_trip_completes(run):
    _, model, queries = run
    assert queries == ["NICE COPD discharge"]
    assert len(model.seen) == 2
    assert any(m.type == "tool" for m in model.seen[1])


def test_model_only_sees_deidentified_text(run):
    _, model, _ = run
    shown = " ".join(str(m.content) for call in model.seen for m in call)
    for identifier in ("Margaret", "Okafor", "James Obi", "485 777 3456"):
        assert identifier not in shown


def test_content_blocks_are_flattened_and_reidentified(run):
    state, _, _ = run
    answer = state["clinician_answer"]
    assert "James Obi" in answer
    assert "internal reasoning" not in answer
    assert "[DATE_X]" not in answer
    assert state["leaked_tokens"]


def test_model_id_env_override(monkeypatch):
    monkeypatch.setenv("NOTEGUARD_MODEL", "google_genai:other")
    assert model_id() == "google_genai:other"
    monkeypatch.setenv("NOTEGUARD_MODEL", " ")
    assert model_id() == DEFAULT_MODEL
