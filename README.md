# Tianji XHS LangGraph (精简版)

这个仓库已经收敛为一个单一目标项目：
`LangGraph + Streamlit` 小红书文案生成器。

## 保留内容

- 入口应用：`run/demo_agent_metagpt_refactored.py`
- 工作流核心：`spoil/spoil_agent/*`
- LLM/Embedding 封装：`spoil/knowledges/langchain_onlinellm/models.py`
- 场景配置资源：`spoil/spoil_agent/resources/scene_attribute.json`
- RAG 语料：`temp/tianji-chinese/RAG/*`

其余与 Metagpt、Prompt 工具链、微调脚本、历史 demo、文档等无关内容已删除。

## demo_agent_metagpt_refactored 梳理

调用链如下：

1. `run/demo_agent_metagpt_refactored.py`
2. `build_retrievers()` 构建各场景 Chroma 检索器
3. `build_xhs_workflow()` 组装 LangGraph 节点图
4. 工作流节点执行：
   - `intent_node`：内容分类
   - `refine_node`：属性抽取
   - `question_node`：缺信息追问
   - `rag_node`：本地 RAG 检索
   - `extend_query_node`：联网搜索查询扩展
   - `search_node`：Tavily 搜索
   - `fillter_web_node`：网页筛选与抓取
   - `answer_node`：生成最终小红书文案

## 环境准备

建议 Python 3.10+。

```bash
pip install -r requirements.txt
```

新建 `.env`（可参考 `.env.example`）：

```env
OPENAI_API_KEY=
TAVILY_API_KEY=
HF_ENDPOINT=https://hf-mirror.com
```

说明：
- `OPENAI_API_KEY` 用于 SiliconFlow OpenAI 兼容接口调用。
- `TAVILY_API_KEY` 可选；不填则关闭联网搜索能力。
- 本地无 `temp/tianji-chinese` 时会自动尝试下载数据集。

## 运行

```bash
streamlit run run/demo_agent_metagpt_refactored.py
```

## 目录结构

```text
run/
  demo_agent_metagpt_refactored.py
spoil/
  __init__.py
  knowledges/langchain_onlinellm/models.py
  spoil_agent/
    workflow.py
    config/
    nodes/
    prompts/
    resources/scene_attribute.json
    utils/
temp/tianji-chinese/RAG/
```
