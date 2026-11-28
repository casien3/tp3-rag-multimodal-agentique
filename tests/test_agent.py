"""Tests des étapes 5 et 6 : outil agentique et graphe ReAct (LLM scripté)."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from rag_mm.agent import ask, build_agent
from rag_mm.tools import retriever_tool


class ScriptedLLM(GenericFakeChatModel):
    """LLM factice qui rejoue des messages ; bind_tools est sans effet."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*messages: AIMessage) -> ScriptedLLM:
    return ScriptedLLM(messages=iter(messages))


def tool_call(**args) -> AIMessage:
    return AIMessage(
        content="Je dois chercher dans le document.",
        tool_calls=[{"name": "retriever_tool", "args": args, "id": "call_1"}],
    )


# ---- Étape 5 : outil -------------------------------------------------------
def test_tool_metadata_guides_the_llm():
    assert retriever_tool.name == "retriever_tool"
    assert "document" in retriever_tool.description.lower()
    props = retriever_tool.args_schema.model_json_schema()["properties"]
    assert set(props) == {"query", "image_path", "content_type", "k"}
    assert all("description" in p for p in props.values())


def test_tool_text_search(indexed):
    content, artifact = retriever_tool.func(query="multi-head attention", content_type="text", k=3)
    assert content.count("TEXTE |") == 3
    assert len(artifact) == 3 and artifact[0]["type"] == "texte"


def test_tool_image_query_and_errors(indexed, extraction):
    content, artifact = retriever_tool.func(image_path=str(extraction.image_files[0]), content_type="image", k=2)
    assert "IMAGE |" in content and artifact[0]["score"] > 0.99

    message, artifact = retriever_tool.func(query="a", image_path="b.png")
    assert message.startswith("Erreur") and artifact == []

    message, artifact = retriever_tool.func(image_path="/n/existe/pas.png")
    assert message.startswith("Erreur de recherche") and artifact == []


# ---- Étape 6 : graphe ReAct --------------------------------------------------
def test_react_cycle_calls_tool_then_answers(indexed):
    llm = scripted(
        tool_call(query="multi-head attention", content_type="text", k=3),
        AIMessage(content="L'attention multi-têtes permet de ... (page 5)."),
    )
    run = ask(build_agent(llm), "Pourquoi plusieurs têtes d'attention ?", verbose=False)

    assert [s["phase"] for s in run.steps] == ["Reasoning", "Action", "Observation", "Response"]
    assert run.used_tool and run.tool_calls[0]["args"]["query"] == "multi-head attention"
    assert len(run.hits) == 3
    assert "attention multi-têtes" in run.answer


def test_agent_answers_directly_without_tool(indexed):
    run = ask(build_agent(scripted(AIMessage(content="Bonjour !"))), "Bonjour", verbose=False)
    assert not run.used_tool and run.answer == "Bonjour !"


def test_agent_can_chain_two_searches_with_image(indexed, extraction):
    img = extraction.image_files[0]
    llm = scripted(
        tool_call(image_path=img.as_posix(), content_type="image", k=2),
        tool_call(query="encoder decoder stack", content_type="text", k=2),
        AIMessage(content="Synthèse image + texte."),
    )
    run = ask(build_agent(llm), "Explique cette figure", image=img, verbose=False)
    assert len(run.tool_calls) == 2
    assert {h["type"] for h in run.hits} == {"image", "texte"}
    assert run.answer == "Synthèse image + texte."
