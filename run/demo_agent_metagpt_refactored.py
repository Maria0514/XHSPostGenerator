"""Streamlit entrypoint: LangGraph XHS copywriting generator (refactored)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from streamlit_chat import message
from tavily import TavilyClient

from spoil import TIANJI_PATH
from spoil.knowledges.langchain_onlinellm.models import SiliconFlowEmbeddings
from spoil.spoil_agent import build_xhs_workflow
from spoil.spoil_agent.config import RAG_SCENE_MAP, SCENE_OPTIONS
from spoil.spoil_agent.spoilState import SpoilState

# Disable Chroma telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"

load_dotenv()


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return SiliconFlowEmbeddings()


def _sanitize_jsonl_line(text: str) -> str:
    text = text.replace("\t", "")
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)


def build_retrievers(force: bool = False):
    embeddings = get_embeddings()
    retrievers: Dict[str, Any] = {}
    dataset_root = os.path.join(TIANJI_PATH, "temp", "tianji-chinese")

    if not os.path.exists(dataset_root):
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="sanbu/tianji-chinese",
            local_dir=dataset_root,
            repo_type="dataset",
            local_dir_use_symlinks=False,
            endpoint=os.environ.get("HF_ENDPOINT", None),
        )

    for scene_id, (_, folder) in RAG_SCENE_MAP.items():
        if not folder:
            continue

        data_path = os.path.join(dataset_root, "RAG", folder)
        jsonl_path = os.path.join(data_path, "examples.jsonl")
        if not os.path.exists(jsonl_path):
            continue

        persist = os.path.join(TIANJI_PATH, "temp", f"chromadb_{folder}")

        if os.path.exists(persist) and not force:
            vectordb = Chroma(persist_directory=persist, embedding_function=embeddings)
        else:
            if force and os.path.exists(persist):
                import shutil

                shutil.rmtree(persist)

            docs: List[Document] = []
            try:
                with open(jsonl_path, "r", encoding="utf-8-sig") as file:
                    for line_no, line in enumerate(file, start=1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(_sanitize_jsonl_line(line))
                        except Exception:
                            continue

                        text = (obj.get("text") or "").strip()
                        if not text:
                            continue

                        metadata: Dict[str, Any] = {
                            "scene_id": str(obj.get("scene_id") or scene_id),
                            "id": str(obj.get("id") or f"{folder}-{line_no}"),
                            "type": str(obj.get("type") or "example"),
                            "source": jsonl_path,
                            "line": line_no,
                        }

                        scene_name = obj.get("scene_name")
                        if isinstance(scene_name, str) and scene_name.strip():
                            metadata["scene_name"] = scene_name.strip()

                        attrs = obj.get("attrs")
                        if isinstance(attrs, dict):
                            for key, value in attrs.items():
                                if isinstance(key, str) and isinstance(value, str) and value.strip():
                                    metadata[f"attr_{key}"] = value.strip()

                        tags = obj.get("tags")
                        if isinstance(tags, list):
                            tag_list = [str(tag).strip() for tag in tags if str(tag).strip()]
                            if tag_list:
                                metadata["tags"] = "|".join(tag_list[:20])

                        docs.append(Document(page_content=text, metadata=metadata))
            except Exception:
                continue

            if not docs:
                continue

            vectordb = Chroma.from_documents(
                documents=docs,
                embedding=embeddings,
                persist_directory=persist,
            )

        retrievers[scene_id] = vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 5},
        )

    return retrievers


RAG_RETRIEVERS = build_retrievers(force=False)
TAVILY_KEY = os.getenv("TAVILY_API_KEY", "")
TAVILY_CLIENT = TavilyClient(api_key=TAVILY_KEY) if TAVILY_KEY else None


@st.cache_resource(show_spinner=False)
def get_app():
    return build_xhs_workflow(RAG_RETRIEVERS, TAVILY_CLIENT)


APP = get_app()


st.set_page_config(page_title="小红书文案生成器", page_icon="✨")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "scene_label" not in st.session_state:
    st.session_state["scene_label"] = ""
if "scene_attributes" not in st.session_state:
    st.session_state["scene_attributes"] = {}
if "enable_se" not in st.session_state:
    st.session_state["enable_se"] = False
if "chat_completed" not in st.session_state:
    st.session_state["chat_completed"] = False


def reset_chat():
    st.session_state["chat_history"] = []
    st.session_state["scene_label"] = ""
    st.session_state["scene_attributes"] = {}
    st.session_state["chat_completed"] = False


with st.sidebar:
    st.markdown("## 支持内容类型")
    for item in SCENE_OPTIONS:
        st.write(item)
    st.markdown("---")
    st.markdown("### 当前内容类型")
    st.write(st.session_state["scene_label"])
    st.markdown("### 文案属性")
    st.write(st.session_state["scene_attributes"])
    st.markdown("---")
    st.checkbox("启用联网搜索（需 TAVILY_API_KEY）", key="enable_se")
    st.button("清空对话", on_click=reset_chat)


st.title("✨ 小红书智能文案生成器")

for idx, turn in enumerate(st.session_state["chat_history"]):
    if turn["role"] == "user":
        message(turn["content"], is_user=True, key=f"user_{idx}")
    else:
        message(turn["content"], is_user=False, key=f"assistant_{idx}")


if user_input := st.chat_input("告诉我你想创作什么样的小红书文案..."):
    if st.session_state.get("chat_completed", False):
        reset_chat()

    st.session_state["chat_history"].append({"role": "user", "content": user_input})

    init_state: SpoilState = {
        "user_input": user_input,
        "chat_history": st.session_state["chat_history"],
        "scene_label": st.session_state.get("scene_label", ""),
        "scene_attributes": st.session_state.get("scene_attributes", {}),
        "retrieved_docs": [],
        "search_enabled": st.session_state.get("enable_se", False),
        "search_queries": [],
        "search_results": {},
        "search_context": "",
        "final_answer": "",
        "need_more_info": False,
        "chat_completed": False,
    }

    message(user_input, is_user=True, key=f"user_{len(st.session_state['chat_history'])}")

    with st.spinner("思考中..."):
        result = APP.invoke(init_state)

    if result.get("scene_label"):
        st.session_state["scene_label"] = result["scene_label"]
    if result.get("scene_attributes"):
        st.session_state["scene_attributes"] = result["scene_attributes"]

    assistant_text = result.get("final_answer", "")
    if assistant_text:
        if result.get("chat_completed") is True:
            st.session_state["chat_completed"] = True
        st.session_state["chat_history"].append({"role": "assistant", "content": assistant_text})
        message(assistant_text, is_user=False, key=f"assistant_{len(st.session_state['chat_history'])}")
        st.rerun()

    if result.get("need_more_info") and not assistant_text:
        fallback = "我还需要更多场景信息，请继续补充。"
        st.session_state["chat_history"].append({"role": "assistant", "content": fallback})
        message(fallback, is_user=False, key=f"assistant_{len(st.session_state['chat_history'])}")
        st.rerun()
