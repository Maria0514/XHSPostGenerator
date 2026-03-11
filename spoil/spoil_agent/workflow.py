"""LangGraph workflow builder for XHS copywriting."""

from __future__ import annotations

from typing import Any, Dict

from langgraph.graph import END, StateGraph

from spoil.knowledges.langchain_onlinellm.models import SiliconFlowLLM

from .nodes import (
    answer_node,
    extend_query_node,
    fillter_web_node,
    intent_node,
    question_node,
    rag_node,
    refine_node,
    search_node,
)
from .spoilState import SpoilState


def build_xhs_workflow(retrievers: Dict[str, Any], tavily_client: Any = None):
    """Build and compile the XHS LangGraph workflow."""
    workflow = StateGraph(SpoilState)

    intent_llm = SiliconFlowLLM(model="deepseek-ai/DeepSeek-V3.2")
    refine_llm = SiliconFlowLLM(model="deepseek-ai/DeepSeek-V3.2")
    question_llm = SiliconFlowLLM(model="deepseek-ai/DeepSeek-V3.2")
    extend_query_llm = SiliconFlowLLM(model="deepseek-ai/DeepSeek-V3.2")
    filter_web_llm = SiliconFlowLLM(model="deepseek-ai/DeepSeek-V3.2")
    answer_llm = SiliconFlowLLM(model="deepseek-ai/DeepSeek-V3.2")

    workflow.add_node("intent", lambda state: intent_node(state, intent_llm))
    workflow.add_node("refine", lambda state: refine_node(state, refine_llm))
    workflow.add_node("rag", lambda state: rag_node(state, retrievers))
    workflow.add_node("question", lambda state: question_node(state, question_llm))
    workflow.add_node("extend_query", lambda state: extend_query_node(state, extend_query_llm))
    workflow.add_node("search", lambda state: search_node(state, tavily_client))
    workflow.add_node("fillter_web", lambda state: fillter_web_node(state, filter_web_llm))
    workflow.add_node("answer", lambda state: answer_node(state, answer_llm))

    workflow.set_entry_point("intent")
    workflow.add_edge("intent", "refine")

    def after_refine(state: SpoilState):
        return "question" if state.get("need_more_info") else "rag"

    workflow.add_conditional_edges("refine", after_refine, {"rag": "rag", "question": "question"})
    workflow.add_edge("question", END)

    def after_rag(state: SpoilState):
        return "extend_query" if state.get("search_enabled") else "answer"

    workflow.add_conditional_edges(
        "rag",
        after_rag,
        {"extend_query": "extend_query", "answer": "answer"},
    )
    workflow.add_edge("extend_query", "search")
    workflow.add_edge("search", "fillter_web")
    workflow.add_edge("fillter_web", "answer")
    workflow.add_edge("answer", END)

    return workflow.compile()
