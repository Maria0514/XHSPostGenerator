"""Follow-up question node."""

from __future__ import annotations

import re
from typing import Any

from ..config import SCENE_JSON
from ..prompts import QUESTION_PROMPT_TEMPLATE
from ..spoilState import SpoilState
from ..utils import (
    extract_attribute_descriptions,
    extract_single_type_attributes_and_examples,
)


def _scene_id(scene_label: str) -> str:
    match = re.search(r"\d+", scene_label or "")
    return match.group(0) if match else ""


def llm_invoke(prompt: str, llm: Any) -> str:
    if hasattr(llm, "invoke"):
        return llm.invoke(prompt)
    if hasattr(llm, "_call"):
        return llm._call(prompt)
    return llm(prompt)


def question_node(state: SpoilState, llm: Any):
    if state.get("final_answer"):
        final_answer = state.get("final_answer", "")
        updated_history = state.get("chat_history", []) + [
            {"role": "assistant", "content": final_answer}
        ]
        return {
            "final_answer": final_answer,
            "need_more_info": True,
            "chat_history": updated_history,
        }

    scene_id = _scene_id(state.get("scene_label", ""))
    scene, _, _ = extract_single_type_attributes_and_examples(SCENE_JSON, scene_id)
    attrs = state.get("scene_attributes") or {}
    desc = extract_attribute_descriptions(SCENE_JSON, attrs)

    prompt = QUESTION_PROMPT_TEMPLATE.format(
        scene=scene,
        scene_attributes=attrs,
        scene_attributes_description=desc,
    )
    rsp = llm_invoke(prompt, llm)
    text = rsp if isinstance(rsp, str) else getattr(rsp, "content", str(rsp))

    if text.strip() == "Full":
        return {"need_more_info": False}

    updated_history = state.get("chat_history", []) + [{"role": "assistant", "content": text}]
    return {
        "final_answer": text,
        "need_more_info": True,
        "chat_history": updated_history,
    }
