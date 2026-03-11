"""Scene attribute extraction node."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

try:
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

from ..config import SCENE_JSON
from ..prompts import REFINE_PROMPT_TEMPLATE
from ..spoilState import SpoilState
from ..utils import (
    extract_attribute_descriptions,
    extract_single_type_attributes_and_examples,
    has_empty_values,
    is_number_in_types,
)


def _scene_id(scene_label: str) -> str:
    match = re.search(r"\d+", scene_label or "")
    return match.group(0) if match else ""


def format_history(history: List[Dict[str, str]]) -> str:
    return str(history)


def _sanitize_json(text: str) -> str:
    return text.replace("```json", "").replace("```", "").strip()


def llm_invoke(prompt: str, llm: Any) -> str:
    if hasattr(llm, "invoke"):
        return llm.invoke(prompt)
    if hasattr(llm, "_call"):
        return llm._call(prompt)
    return llm(prompt)


def ensure_scene_attributes(scene_id: str, current: Dict[str, str]) -> Dict[str, str]:
    if scene_id and current:
        return current
    _, attrs, _ = extract_single_type_attributes_and_examples(SCENE_JSON, scene_id)
    if not attrs:
        return current
    return {attr: current.get(attr, "") for attr in attrs}


def refine_node(state: SpoilState, llm: Any):
    scene_id = _scene_id(state.get("scene_label", "").strip())

    if (
        not scene_id
        or scene_id == "None"
        or not scene_id.isdigit()
        or not is_number_in_types(SCENE_JSON, int(scene_id))
    ):
        if st is not None:
            try:
                st.warning("当前仅支持小红书文案创作场景，已退化为单轮回答。")
            except Exception:
                pass
        rsp = llm_invoke(state["user_input"], llm=llm)
        text = rsp if isinstance(rsp, str) else getattr(rsp, "content", str(rsp))
        return {"need_more_info": True, "final_answer": text}

    base_attrs = ensure_scene_attributes(scene_id, state.get("scene_attributes", {}))
    scene, _, _ = extract_single_type_attributes_and_examples(SCENE_JSON, scene_id)
    desc = extract_attribute_descriptions(SCENE_JSON, base_attrs)

    refine_prompt = REFINE_PROMPT_TEMPLATE.format(
        instruction=format_history(state["chat_history"]),
        scene=scene,
        scene_attributes=base_attrs,
        scene_attributes_description=desc,
    )
    refined_text = llm_invoke(refine_prompt, llm)
    refined = (
        refined_text if isinstance(refined_text, str) else getattr(refined_text, "content", "")
    )

    merged = dict(base_attrs)
    try:
        parsed = json.loads(_sanitize_json(refined))
        if isinstance(parsed, dict):
            merged.update(parsed)
    except Exception:
        pass

    need_more_info = has_empty_values(merged)
    return {"scene_attributes": merged, "need_more_info": need_more_info}
