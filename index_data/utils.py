import os
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

COLLECTION_NAME = "research_papers"
MILVUS_URI = "http://34.46.107.62:19530"
MILVUS_TOKEN = ""
EMB_MODEL = "gemini-embedding-001"

os.environ["GOOGLE_API_KEY"] = "AIzaSyAvWQeXE0Z_dGLCtxM71bfkzgctHPQyyCQ"


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMB_MODEL)


def chunk_documents(
    docs: List[Document], chunk_size: int, chunk_overlap: int
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def get_index_params(index_type: str) -> Dict[str, Any]:
    if index_type == "HNSW":
        return {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 16, "efConstruction": 200},
        }
    if index_type == "IVF_PQ":
        return {
            "index_type": "IVF_PQ",
            "metric_type": "COSINE",
            "params": {"nlist": 128, "m": 8, "nbits": 8},
        }
    if index_type == "DISKANN":
        return {
            "index_type": "DISKANN",
            "metric_type": "COSINE",
            "params": {},
        }
    raise ValueError(f"Unsupported INDEX_TYPE: {index_type}")


def get_search_params(index_type: str) -> Dict[str, Any]:
    if index_type == "HNSW":
        return {"metric_type": "COSINE", "params": {"ef": 64}}
    if index_type == "IVF_PQ":
        return {"metric_type": "COSINE", "params": {"nprobe": 10}}
    if index_type == "DISKANN":
        return {"metric_type": "COSINE", "params": {"search_list": 20}}
    return {"metric_type": "COSINE", "params": {}}
