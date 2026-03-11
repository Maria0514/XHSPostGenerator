"""Final answer generation node."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from ..config import SCENE_JSON
from ..prompts import ANSWER_PROMPT_TEMPLATE
from ..spoilState import SpoilState
from ..utils import extract_single_type_attributes_and_examples


def _scene_id(scene_label: str) -> str:
    match = re.search(r"\d+", scene_label or "")
    return match.group(0) if match else ""


def format_history(history: List[Dict[str, str]]) -> str:
    return str(history)


def llm_invoke(prompt: str, llm: Any) -> str:
    if hasattr(llm, "invoke"):
        return llm.invoke(prompt)
    if hasattr(llm, "_call"):
        return llm._call(prompt)
    return llm(prompt)


def _format_rag_docs(docs: List[str]) -> str:
    if not docs:
        return ""
    return "\n\n".join(docs[:5])


def _format_search_results(results: Dict[str, Any]) -> str:
    if not results:
        return ""
    lines: List[str] = []
    for _, items in results.items():
        for item in items:
            url = item.get("url") or item.get("link")
            content = item.get("content") or item.get("snippet") or ""
            title = item.get("title", "")
            lines.append(f"{title}\n{url}\n{content}")
    return "\n\n".join(lines[:5])


def answer_node(state: SpoilState, llm: Any):
    scene_id = _scene_id(state.get("scene_label", ""))
    scene, _, _ = extract_single_type_attributes_and_examples(SCENE_JSON, scene_id)
    rag_ctx = _format_rag_docs(state.get("retrieved_docs", []))
    search_ctx = state.get("search_context") or _format_search_results(
        state.get("search_results", {})
    )

    prompt = ANSWER_PROMPT_TEMPLATE.format(
        scene=scene,
        scene_attributes=state.get("scene_attributes", {}),
        rag_context=rag_ctx,
        search_context=search_ctx,
        history=format_history(state["chat_history"]),
    )

    rsp = llm_invoke(prompt, llm)
    ans = rsp if isinstance(rsp, str) else getattr(rsp, "content", str(rsp))
    return {"final_answer": ans, "chat_completed": True}
