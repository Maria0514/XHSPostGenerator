"""Webpage filtering and content extraction node."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from loguru import logger

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    requests = None
    BeautifulSoup = None

from ..prompts import SELECT_WEBPAGE_PROMPT_TEMPLATE
from ..spoilState import SpoilState

BLOCKED_DOMAINS = {
    "zhihu.com",
    "baidu.com",
    "sohu.com",
    "qq.com",
    "360.cn",
    "bing.com",
    "sogou.com",
    "sm.cn",
}


def llm_invoke(prompt: str, llm: Any) -> str:
    if hasattr(llm, "invoke"):
        return llm.invoke(prompt)
    if hasattr(llm, "_call"):
        return llm._call(prompt)
    return llm(prompt)


def _is_blocked_domain(url: str) -> bool:
    try:
        domain = urlparse(url).netloc.lower().replace("www.", "")
        return any(blocked in domain for blocked in BLOCKED_DOMAINS)
    except Exception:
        return False


def _fetch_webpage_content(url: str, timeout: int = 6) -> Optional[str]:
    if not requests or not BeautifulSoup or _is_blocked_domain(url):
        return None

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            )
        }
        response = requests.get(url, headers=headers, timeout=timeout)
        if response.status_code != 200:
            return None

        response.encoding = response.apparent_encoding or "utf-8"
        soup = BeautifulSoup(response.text, "html.parser")

        for script in soup(["script", "style"]):
            script.decompose()

        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.find(class_=lambda x: x and "content" in x.lower())
            or soup.find(class_=lambda x: x and "article" in x.lower())
            or soup.body
        )
        text = (
            main_content.get_text(separator="\n", strip=True)
            if main_content
            else soup.get_text(separator="\n", strip=True)
        )

        lines = [line.strip() for line in text.split("\n") if line.strip()]
        cleaned = "\n".join(lines)
        if len(cleaned) > 2000:
            cleaned = cleaned[:2000] + "..."
        return cleaned or None
    except Exception:
        return None


def _select_webpages(state: SpoilState, search_results: Dict[str, Any], llm: Any) -> List[Dict[str, str]]:
    formatted_results = []
    seen_urls = set()

    for _, result_list in search_results.items():
        if not isinstance(result_list, list):
            continue
        for item in result_list:
            if not isinstance(item, dict):
                continue
            url = (item.get("url") or item.get("link") or "").strip()
            if not url or url in seen_urls or _is_blocked_domain(url):
                continue
            seen_urls.add(url)
            formatted_results.append(
                {
                    "url": url,
                    "title": (item.get("title") or "").strip(),
                    "snippet": (item.get("content") or item.get("snippet") or "").strip(),
                }
            )

    if not formatted_results:
        return []

    prompt = SELECT_WEBPAGE_PROMPT_TEMPLATE.format(
        user_input=state.get("user_input", ""),
        scene_attributes=str(state.get("scene_attributes", {})),
        search_results=str(formatted_results[:10]),
    )

    try:
        rsp = llm_invoke(prompt, llm)
        text = rsp if isinstance(rsp, str) else getattr(rsp, "content", str(rsp))
        cleaned = text.replace("```", "").replace("```json", "").strip()
        selected = ast.literal_eval(cleaned)
        if not isinstance(selected, list):
            return []

        valid = []
        for item in selected:
            if isinstance(item, dict) and item.get("url"):
                valid.append(item)
        return valid[:5]
    except Exception:
        return []


def _fallback_webpages(search_results: Dict[str, Any]) -> List[Dict[str, str]]:
    selected = []
    seen_urls = set()

    for _, result_list in search_results.items():
        if not isinstance(result_list, list):
            continue
        for item in result_list:
            if not isinstance(item, dict):
                continue
            url = (item.get("url") or item.get("link") or "").strip()
            if not url or url in seen_urls or _is_blocked_domain(url):
                continue
            seen_urls.add(url)
            selected.append({"url": url, "reason": "auto-selected"})
            if len(selected) >= 5:
                return selected

    return selected


def _fetch_and_format_webpage(item: Dict[str, str]) -> Optional[str]:
    url = item.get("url", "").strip()
    if not url:
        return None

    content = _fetch_webpage_content(url)
    if not content:
        return None

    reason = item.get("reason", "")
    title = item.get("title") or url
    logger.info("Fetched webpage: {}", url)
    return f"【{title}】\n{reason}\n\n{content}"


def fillter_web_node(state: SpoilState, llm: Any = None):
    raw: Dict[str, Any] = state.get("search_results") or {}
    if not raw:
        return {"search_context": ""}

    selected_webpages = _select_webpages(state, raw, llm) if llm else []
    if not selected_webpages:
        selected_webpages = _fallback_webpages(raw)
    if not selected_webpages:
        return {"search_context": ""}

    contents: List[str] = []
    with ThreadPoolExecutor(max_workers=min(5, len(selected_webpages))) as executor:
        future_to_item = {
            executor.submit(_fetch_and_format_webpage, item): item for item in selected_webpages
        }
        for future in as_completed(future_to_item):
            try:
                result = future.result()
                if result:
                    contents.append(result)
            except Exception:
                pass

    if not contents:
        return {"search_context": ""}

    limited = [content[:800] if len(content) > 800 else content for content in contents]
    return {"search_context": "\n\n---\n\n".join(limited)}
