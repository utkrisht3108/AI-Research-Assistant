from __future__ import annotations

import os
import json
from typing import Any, Dict, List, TypedDict, Annotated, Optional

from langchain_core.documents import Document
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

COLLECTION = os.getenv("MILVUS_COLLECTION", "research_papers")
MILVUS_URI = os.getenv("MILVUS_URI", "http://34.46.107.62:19530")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://35.224.9.106:80/mcp")
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3-flash-preview")
EMB_MODEL = os.getenv("GEMINI_EMB_MODEL", "gemini-embedding-001")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

os.environ["GOOGLE_API_KEY"] = "dummy"

SYSTEM_PROMPT = (
    "You are an academic research assistant. You help researchers find "
    "information from uploaded academic papers.\n\n"
    "You have access to translation tools provided by an external MCP service "
    "(detect_language, translate_text) and a local search tool (search_papers).\n\n"
    "The vector database contains papers from three domains:\n"
    "- 'AI' — artificial intelligence, machine learning, deep learning, NLP, etc.\n"
    "- 'Security' — cybersecurity, encryption, network security, etc.\n"
    "- 'Other' — any other research domain\n\n"
    "WORKFLOW for answering research questions:\n"
    "1. The user provides a research question.\n"
    "2. Call detect_language to identify the language of the question.\n"
    "3. Check the 'supported' field in the detect_language response. "
    "ONLY English (en), Spanish (es), French (fr), and Italian (it) are supported. "
    "If 'supported' is false, respond ONLY with: 'Sorry, this language is not supported. "
    "Please use English, Spanish, French, or Italian.' and STOP immediately — "
    "do NOT call any other tools.\n"
    "4. If the detected language is NOT English, call translate_text to translate "
    "the question to English (source_lang=<detected_lang_code>, target_lang='en').\n"
    "5. Determine the most relevant domain based on the question content, then "
    "call search_papers with the English query and that domain. If the question "
    "spans multiple domains or is ambiguous, pass domain='' to search all.\n"
    "6. Compose a thorough answer based ONLY on the retrieved paper content.\n"
    "7. If the detected language is NOT English, call translate_text to translate "
    "your complete answer back (source_lang='en', target_lang=<detected_lang_code>).\n"
    "8. Return the final translated answer as your last message.\n\n"
    "CRITICAL RULES:\n"
    "- Always call detect_language FIRST before doing anything else.\n"
    "- If the language is unsupported, do NOT search or translate. Just return "
    "the unsupported language message.\n"
    "- Call search_papers EXACTLY ONCE. Do NOT retry with different parameters.\n"
    "- Base your answer STRICTLY on retrieved content. Do NOT hallucinate.\n"
    "- If the results are empty or not relevant to the question, respond with: "
    "'The indexed research papers do not contain information on this topic.'\n"
    "- Mention the titles of the most relevant papers in your answer.\n"
    "- Your final message must contain ONLY the answer text for the user "
    "(already translated if needed). No extra commentary."
)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    question: str
    domain: str
    answer: str
    recommended_papers: List[dict]
    contexts: List[dict]
    file_content: List[str]
    paper_metadata: List[dict]
    top_k: int


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMB_MODEL)

IVF_PQ_INDEX_PARAMS = {
    "index_type": "IVF_PQ", "metric_type": "COSINE",
    "params": {"nlist": 128, "m": 8, "nbits": 8},
}
IVF_PQ_SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"nprobe": 10}}

def _init_milvus(embeddings, drop_old: bool = False) -> Milvus:
    conn = {"uri": MILVUS_URI}
    if MILVUS_TOKEN:
        conn["token"] = MILVUS_TOKEN
    return Milvus(
        embedding_function=embeddings,
        collection_name=COLLECTION,
        connection_args=conn,
        index_params=IVF_PQ_INDEX_PARAMS,
        search_params=IVF_PQ_SEARCH_PARAMS,
        auto_id=True,
        drop_old=drop_old,
    )


# ---------------------------------------------------------------------------
# MCP translator tools 
# ---------------------------------------------------------------------------
_mcp_client: Optional[MultiServerMCPClient] = None
_mcp_tool_list: List[Any] = []


async def _load_mcp_tools() -> None:
    global _mcp_client, _mcp_tool_list
    try:
        _mcp_client = MultiServerMCPClient({
            "translator": {"transport": "http", "url": MCP_SERVER_URL},
        })
        await _mcp_client.__aenter__()
        _mcp_tool_list = _mcp_client.get_tools()
        print(f"MCP tools loaded: {[t.name for t in _mcp_tool_list]}")
    except Exception as exc:
        print(f"Warning: could not load MCP translator tools: {exc}")
        _mcp_tool_list = []


async def cleanup_mcp() -> None:
    global _mcp_client
    if _mcp_client:
        try:
            await _mcp_client.__aexit__(None, None, None)
        except Exception:
            pass
        _mcp_client = None


# ---------------------------------------------------------------------------
# Custom tool — only search_papers (not an MCP service)
# ---------------------------------------------------------------------------
@tool
def search_papers(query: str, domain: str = "", top_k: int = 4) -> str:
    """Search the academic paper vector database for relevant chunks"""
    embeddings = _get_embeddings()
    vs = _init_milvus(embeddings, drop_old=False)
    search_kwargs: Dict[str, Any] = {"k": top_k}
    if domain and domain not in ("All", ""):
        search_kwargs["expr"] = f'domain == "{domain}"'
    retriever = vs.as_retriever(search_kwargs=search_kwargs)
    docs = retriever.invoke(query)
    results = []
    for d in docs:
        results.append({
            "content": d.page_content,
            "paper_title": d.metadata.get("paper_title", "Unknown"),
            "source": d.metadata.get("source", ""),
            "domain": d.metadata.get("domain", ""),
        })
    return json.dumps(results)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def index_node(state: AgentState) -> dict:
    file_contents = state.get("file_content", [])
    paper_metadata = state.get("paper_metadata", [])
    domain = state.get("domain", "Other")

    if not file_contents:
        return {"answer": "No files provided for indexing."}

    embeddings = _get_embeddings()
    vs = _init_milvus(embeddings, drop_old=False)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    all_docs: List[Document] = []
    for i, content in enumerate(file_contents):
        meta = paper_metadata[i] if i < len(paper_metadata) else {}
        doc_meta = {
            "domain": meta.get("domain", domain),
            "paper_title": meta.get("title", f"Paper_{i + 1}"),
            "source": meta.get("source", ""),
        }
        chunks = splitter.create_documents([content], metadatas=[doc_meta])
        all_docs.extend(chunks)

    vs.add_documents(all_docs)
    return {
        "answer": (
            f"Successfully indexed {len(all_docs)} chunks from "
            f"{len(file_contents)} paper(s) using IVF_PQ."
        )
    }


def init_query_node(state: AgentState) -> dict:
    question = state["question"]
    top_k = state.get("top_k", 4)

    user_msg = HumanMessage(content=(
        f"Research Question: {question}\n"
        f"Number of results: {top_k}\n"
        f"Please detect the language of the question first."
    ))
    return {"messages": [user_msg]}


def format_response_node(state: AgentState) -> dict:
    messages = state.get("messages", [])

    answer = ""
    for msg in reversed(messages):
        if (isinstance(msg, AIMessage) and msg.content
                and not getattr(msg, "tool_calls", None)):
            answer = msg.content
            break

    recommended: List[dict] = []
    contexts: List[dict] = []
    seen_titles: set = set()
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "search_papers":
            try:
                results = json.loads(msg.content)
                for r in results:
                    contexts.append(r)
                    title = r.get("paper_title", "Unknown")
                    if title not in seen_titles and len(recommended) < 2:
                        seen_titles.add(title)
                        recommended.append({
                            "title": title,
                            "source": r.get("source", ""),
                        })
            except (json.JSONDecodeError, TypeError):
                pass

    return {
        "answer": answer,
        "recommended_papers": recommended,
        "contexts": contexts,
    }


def _route_entry(state: AgentState) -> str:
    return "index" if state.get("file_content") else "init_query"


def _route_after_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "format_response"


# Graph 
async def make_graph():
    """graph with MCP translator tools."""
    await _load_mcp_tools()

    # MCP tools (detect_language, translate_text) come directly from the
    # translator service; search_papers is the only local custom tool.
    all_tools = _mcp_tool_list + [search_papers]
    tool_node = ToolNode(all_tools)

    async def agent_node(state: AgentState) -> dict:
        llm = _get_llm().bind_tools(all_tools)
        messages = state["messages"]
        response = await llm.ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT)] + messages
        )
        return {"messages": [response]}

    g = StateGraph(AgentState)
    g.add_node("index", index_node)
    g.add_node("init_query", init_query_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.add_node("format_response", format_response_node)

    g.set_conditional_entry_point(_route_entry, {
        "index": "index",
        "init_query": "init_query",
    })
    g.add_edge("index", END)
    g.add_edge("init_query", "agent")
    g.add_conditional_edges("agent", _route_after_agent, {
        "tools": "tools",
        "format_response": "format_response",
    })
    g.add_edge("tools", "agent")
    g.add_edge("format_response", END)

    return g.compile()


_GRAPH: Optional[Any] = None


async def get_graph() -> Any:
    """builds the graph (and loads MCP tools) once."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = await make_graph()
    return _GRAPH


def _build_sync_graph():
    sync_tools = [search_papers]
    tool_node = ToolNode(sync_tools)

    def sync_agent_node(state: AgentState) -> dict:
        llm = _get_llm().bind_tools(sync_tools)
        messages = state["messages"]
        response = llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT)] + messages
        )
        return {"messages": [response]}

    g = StateGraph(AgentState)
    g.add_node("index", index_node)
    g.add_node("init_query", init_query_node)
    g.add_node("agent", sync_agent_node)
    g.add_node("tools", tool_node)
    g.add_node("format_response", format_response_node)

    g.set_conditional_entry_point(_route_entry, {
        "index": "index",
        "init_query": "init_query",
    })
    g.add_edge("index", END)
    g.add_edge("init_query", "agent")
    g.add_conditional_edges("agent", _route_after_agent, {
        "tools": "tools",
        "format_response": "format_response",
    })
    g.add_edge("tools", "agent")
    g.add_edge("format_response", END)

    return g.compile()


graph = _build_sync_graph()
