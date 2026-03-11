"""Scene metadata helpers for the XHS LangGraph workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

RESOURCE_DIR = Path(__file__).resolve().parent.parent / "resources"
SCENE_FILE = RESOURCE_DIR / "scene_attribute.json"


def load_scene_json() -> Dict[str, Any]:
    """Load scene metadata from local resources."""
    with open(SCENE_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_all_types(json_data: Dict[str, Any]) -> list[str]:
    scene_types = json_data.get("scene_types", {})
    return [item.get("type", "") for item in scene_types.values() if item.get("type")]


def extract_all_types_and_examples(json_data: Dict[str, Any]) -> Dict[str, str]:
    scene_types = json_data.get("scene_types", {})
    return {
        item.get("type", ""): item.get("example", "")
        for item in scene_types.values()
        if item.get("type")
    }


def extract_single_type_attributes_and_examples(
    json_data: Dict[str, Any], type_number: str
) -> Tuple[str | None, list[str] | None, str | None]:
    scene_types = json_data.get("scene_types", {})
    type_prefix = f"{type_number}"
    for item in scene_types.values():
        item_type = item.get("type", "")
        if isinstance(item_type, str) and item_type.startswith(type_prefix):
            return item_type, item.get("attributes"), item.get("example")
    return None, None, None


def extract_attribute_descriptions(
    json_data: Dict[str, Any], attributes: Iterable[str] | Dict[str, Any]
) -> Dict[str, Any]:
    attribute_descriptions = json_data.get("attribute_descriptions", {})
    keys = list(attributes.keys()) if isinstance(attributes, dict) else list(attributes)
    return {attr: attribute_descriptions.get(attr) for attr in keys}


def has_empty_values(values: Dict[str, Any]) -> bool:
    return any(value in ("", None) for value in values.values())


def is_number_in_types(json_data: Dict[str, Any], number: int) -> bool:
    scene_types = json_data.get("scene_types", {})
    prefix = f"{number}"
    for item in scene_types.values():
        item_type = item.get("type", "")
        if isinstance(item_type, str) and item_type.startswith(prefix):
            return True
    return False
