"""Web search node."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from ..spoilState import SpoilState


def _generate_queries(state: SpoilState) -> List[str]:
    attrs = state.get("scene_attributes", {})
    base = state.get("user_input", "")
    scene_label = state.get("scene_label", "")
    queries = [base]
    extra_bits = [v for v in attrs.values() if v]

    if scene_label:
        queries.append(f"场景{scene_label} {base}")
    if extra_bits:
        queries.append(base + " " + " ".join(extra_bits[:3]))

    return [q for q in queries if q]


def _search_query(tavily_client: Any, query: str) -> List[Dict[str, Any]]:
    try:
        resp = tavily_client.search(query, max_results=5)
        return resp.get("results", [])
    except Exception:
        return []


def search_node(state: SpoilState, tavily_client: Any):
    if not tavily_client:
        return {"search_results": {}}

    queries = state.get("search_queries") or _generate_queries(state)
    if not queries:
        return {"search_results": {}}

    results: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(5, len(queries))) as executor:
        future_to_idx = {
            executor.submit(_search_query, tavily_client, q): idx for idx, q in enumerate(queries)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[str(idx)] = future.result()
            except Exception:
                results[str(idx)] = []

    return {"search_results": results}
