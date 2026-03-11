"""Search query expansion node."""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List

from loguru import logger

from ..config import SCENE_JSON
from ..prompts import EXTEND_QUERY_PROMPT_TEMPLATE
from ..spoilState import SpoilState
from ..utils import extract_single_type_attributes_and_examples


def _scene_id(scene_label: str) -> str:
    match = re.search(r"\d+", scene_label or "")
    return match.group(0) if match else ""


def llm_invoke(prompt: str, llm: Any) -> str:
    if hasattr(llm, "invoke"):
        return llm.invoke(prompt)
    if hasattr(llm, "_call"):
        return llm._call(prompt)
    return llm(prompt)


def _fallback_queries(state: SpoilState) -> List[str]:
    base = (state.get("user_input") or "").strip()
    attrs = state.get("scene_attributes") or {}
    extra_bits = [v for v in attrs.values() if isinstance(v, str) and v.strip()]

    queries: List[str] = []
    if base:
        queries.append(base)
    if extra_bits:
        queries.append(" ".join(extra_bits[:2]))
        if base:
            queries.append(base + " " + " ".join(extra_bits[:2]))
        queries.append(" ".join(extra_bits[:3]) + " 真实性")
    if base or extra_bits:
        queries.append("小红书 " + (base + " " + " ".join(extra_bits[:2])).strip())

    dedup: List[str] = []
    seen = set()
    for q in queries:
        q = q.strip()
        if not q or q in seen:
            continue
        seen.add(q)
        dedup.append(q)
    return dedup[:5]


def extend_query_node(state: SpoilState, llm: Any):
    base = (state.get("user_input") or "").strip()
    attrs = state.get("scene_attributes") or {}
    scene_id = _scene_id(state.get("scene_label") or "")
    chat_history = state.get("chat_history") or []

    if not base:
        return {"search_queries": []}

    scene = ""
    if scene_id:
        try:
            scene, _, _ = extract_single_type_attributes_and_examples(SCENE_JSON, scene_id)
        except Exception:
            scene = ""

    prompt = EXTEND_QUERY_PROMPT_TEMPLATE.format(
        chat_history=str(chat_history),
        user_input=base,
        scene_attributes=str(attrs),
        scene=scene or "通用",
    )

    try:
        rsp = llm_invoke(prompt, llm)
        text = rsp if isinstance(rsp, str) else getattr(rsp, "content", str(rsp))
        cleaned = text.replace("```", "").replace("```list", "").strip()
        queries = ast.literal_eval(cleaned)
        if not isinstance(queries, list):
            raise ValueError("LLM did not return a list")
        queries = [str(q).strip() for q in queries if str(q).strip()]

        dedup: List[str] = []
        seen = set()
        for q in queries:
            if q in seen:
                continue
            seen.add(q)
            dedup.append(q)
        logger.info("expanded queries: {}", dedup)
        return {"search_queries": dedup[:5]}
    except Exception:
        return {"search_queries": _fallback_queries(state)}
