"""RAG retrieval node."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from ..spoilState import SpoilState


def _scene_id(scene_label: str) -> str:
    match = re.search(r"\d+", scene_label or "")
    return match.group(0) if match else ""


def _collect_user_messages(state: SpoilState, *, min_len: int) -> List[str]:
    history = state.get("chat_history") or []
    messages: List[str] = []
    seen = set()
    for turn in history:
        if not isinstance(turn, dict) or turn.get("role") != "user":
            continue
        content = (turn.get("content") or "").strip()
        if len(content) < min_len or content in seen:
            continue
        seen.add(content)
        messages.append(content)
    return messages


def _build_rag_query(
    state: SpoilState,
    *,
    min_user_input_len: int = 6,
    max_attrs: int = 6,
) -> str:
    user_msgs = _collect_user_messages(state, min_len=min_user_input_len)
    user_query = "\n".join(user_msgs).strip() or (state.get("user_input") or "").strip()

    attrs = state.get("scene_attributes") or {}
    kv_pairs: List[str] = []
    seen_values = set()
    for key, value in attrs.items():
        if len(kv_pairs) >= max_attrs:
            break
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        value = value.strip()
        if not value or value in seen_values:
            continue
        seen_values.add(value)
        kv_pairs.append(f"{key}={value}")

    if user_query and kv_pairs:
        return f"{user_query}\n属性：" + "；".join(kv_pairs)
    return user_query


def rag_node(state: SpoilState, retrievers: Dict[str, Any]):
    scene_id = _scene_id(state.get("scene_label", ""))
    retriever = retrievers.get(scene_id)
    docs = []

    if retriever:
        try:
            query = _build_rag_query(state)
            docs = retriever.invoke(query) or []
        except Exception:
            docs = []

    doc_texts = [d.page_content for d in docs][:3]
    return {"retrieved_docs": doc_texts}
