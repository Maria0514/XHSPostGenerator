"""Intent classification node."""

from __future__ import annotations

from typing import Any, Dict, List

from loguru import logger

from ..config import SCENE_EXAMPLES, SCENE_OPTIONS
from ..prompts import INTENT_PROMPT_TEMPLATE
from ..spoilState import SpoilState


def format_history(history: List[Dict[str, str]]) -> str:
    return str(history)


def llm_invoke(prompt: str, llm: Any) -> str:
    if hasattr(llm, "invoke"):
        return llm.invoke(prompt)
    if hasattr(llm, "_call"):
        return llm._call(prompt)
    return llm(prompt)


def intent_node(state: SpoilState, llm: Any):
    prompt = INTENT_PROMPT_TEMPLATE.format(
        instruction=format_history(state["chat_history"]),
        scene=SCENE_OPTIONS,
        scene_example=SCENE_EXAMPLES,
    )
    rsp = llm_invoke(prompt, llm)
    intent = rsp if isinstance(rsp, str) else getattr(rsp, "content", str(rsp))
    intent = intent.strip()
    logger.info("intent result: {}", intent)
    return {"scene_label": intent}
