"""LLM and Embedding wrappers used by the LangGraph XHS app."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from langchain.embeddings.base import Embeddings
from langchain.pydantic_v1 import BaseModel, root_validator
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from zhipuai import ZhipuAI


class ZhipuLLM(LLM):
    """Custom LLM wrapper for ZhipuAI."""

    client: Any = None
    model_name: str = "glm-4-flash"

    def __init__(self, model: str = "glm-4-flash"):
        super().__init__()
        self.model_name = model or "glm-4-flash"
        self.client = ZhipuAI(api_key=os.environ.get("ZHIPUAI_API_KEY"))

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model_name": "ZhipuAI"}

    @property
    def _llm_type(self) -> str:
        return "ZhipuAI"


class SiliconFlowLLM(LLM):
    """Custom LLM wrapper for SiliconFlow OpenAI-compatible endpoint."""

    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    base_url: str = "https://api.siliconflow.cn/v1"
    token: Optional[str] = None
    client: Any = None

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct"):
        super().__init__()
        self.model_name = model or "Qwen/Qwen2.5-7B-Instruct"

        from openai import OpenAI

        self.token = os.getenv("OPENAI_API_KEY")
        if not self.token:
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        self.client = OpenAI(api_key=self.token, base_url=self.base_url)

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "你是小红书文案生成专家，请输出真实、有吸引力且结构清晰的文案。",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=4096,
            temperature=0.7,
            response_format={"type": "text"},
        )
        return response.choices[0].message.content

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model_name": self.model_name}

    @property
    def _llm_type(self) -> str:
        return "SiliconFlow"


class ZhipuAIEmbeddings(BaseModel, Embeddings):
    """ZhipuAI embedding wrapper."""

    zhipuai_api_key: Optional[str] = None

    @root_validator()
    def validate_environment(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        values["zhipuai_api_key"] = values.get("zhipuai_api_key") or os.getenv("ZHIPUAI_API_KEY")
        try:
            import zhipuai

            zhipuai.api_key = values["zhipuai_api_key"]
            values["client"] = zhipuai.ZhipuAI()
        except ImportError as exc:
            raise ValueError("zhipuai package not found, run: pip install zhipuai") from exc
        return values

    def _embed(self, text: str) -> List[float]:
        try:
            resp = self.client.embeddings.create(model="embedding-3", input=text)
            return resp.data[0].embedding
        except Exception as exc:
            raise ValueError(f"Embedding request failed: {exc}") from exc

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]


class SiliconFlowEmbeddings(BaseModel, Embeddings):
    """SiliconFlow embedding wrapper via OpenAI SDK."""

    openai_api_key: Optional[str] = None
    model_name: str = "BAAI/bge-m3"

    @root_validator()
    def validate_environment(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        values["openai_api_key"] = values.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
        if not values["openai_api_key"]:
            raise ValueError("OpenAI API key not found")

        try:
            from openai import OpenAI

            values["client"] = OpenAI(
                api_key=values["openai_api_key"],
                base_url="https://api.siliconflow.cn/v1",
            )
        except ImportError as exc:
            raise ValueError("openai package not found, run: pip install openai") from exc
        return values

    def _embed(self, text: str) -> List[float]:
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text,
                encoding_format="float",
            )
            return response.data[0].embedding
        except Exception as exc:
            raise ValueError(f"Embedding request failed: {exc}") from exc

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]
