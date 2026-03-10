import os
import sys
import time
import argparse
import glob
from typing import List, Dict, Any

import pypdf
from pymilvus import connections, Collection, utility
from langchain_milvus import Milvus
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from utils import (
    MILVUS_URI, MILVUS_TOKEN,
    get_embedding_model, chunk_documents, get_index_params, get_search_params,
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
INDEX_TYPES = ["HNSW", "IVF_PQ", "DISKANN"]


class PrecomputedEmbeddings(Embeddings):
    def __init__(self, vectors: List[List[float]]):
        self.vectors = vectors
        self.idx = 0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        n = len(texts)
        batch = self.vectors[self.idx: self.idx + n]
        self.idx += n
        return batch

    def embed_query(self, text: str) -> List[float]:
        return self.vectors[0] if self.vectors else []


def embed_with_rate_limit(
    embeddings, texts: List[str], batch_size: int = 50, delay: float = 2.0
):
    all_vectors: List[List[float]] = []
    total_sleep = 0.0

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        try:
            vecs = embeddings.embed_documents(batch)
            all_vectors.extend(vecs)
            if i + batch_size < len(texts):
                time.sleep(delay)
                total_sleep += delay
        except Exception as exc:
            print(f"  Retry after error on batch {i}: {exc}")
            time.sleep(10)
            total_sleep += 10
            vecs = embeddings.embed_documents(batch)
            all_vectors.extend(vecs)

    return all_vectors, total_sleep


def _load_papers(papers_dir: str) -> List[Document]:
    if not papers_dir or not os.path.isdir(papers_dir):
        print(f"Error: --papers_dir '{papers_dir}' is not a valid directory.")
        sys.exit(1)

    docs: List[Document] = []
    for ext in ("*.pdf", "*.txt"):
        for path in sorted(glob.glob(os.path.join(papers_dir, ext))):
            title = os.path.basename(path).rsplit(".", 1)[0]
            if path.lower().endswith(".pdf"):
                reader = pypdf.PdfReader(path)
                text = "".join(p.extract_text() or "" for p in reader.pages)
            else:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
            docs.append(Document(
                page_content=text,
                metadata={"paper_title": title, "source": path, "domain": "benchmark"},
            ))

    if not docs:
        print(f"No PDF/TXT files found in {papers_dir}")
        sys.exit(1)

    print(f"Loaded {len(docs)} papers from {papers_dir}")
    return docs


def _collection_storage_bytes(collection_name: str) -> int:
    try:
        connections.connect(uri=MILVUS_URI, token=MILVUS_TOKEN, alias="bench")
        col = Collection(collection_name, using="bench")
        col.flush()
        col.load()

        segments = utility.get_query_segment_info(collection_name, using="bench")
        total = sum(seg.mem_size for seg in segments)
        col.release()
        return total
    except Exception as exc:
        print(f"  Could not get segment info: {exc}")
        return -1


def run_benchmark(
    index_type: str,
    chunked_docs: List[Document],
    vectors: List[List[float]],
) -> Dict[str, Any]:
    collection_name = f"bench_{index_type.lower()}"

    try:
        connections.connect(uri=MILVUS_URI, token=MILVUS_TOKEN, alias="bench_reset")
        if utility.has_collection(collection_name, using="bench_reset"):
            utility.drop_collection(collection_name, using="bench_reset")
    except Exception:
        pass

    mock_embed = PrecomputedEmbeddings(list(vectors))
    idx_params = get_index_params(index_type)
    srch_params = get_search_params(index_type)

    print(f"\n{'='*50}")
    print(f"  Index Type: {index_type}")
    print(f"  Chunks: {len(chunked_docs)}")
    print(f"{'='*50}")

    t0 = time.time()
    Milvus.from_documents(
        chunked_docs,
        mock_embed,
        collection_name=collection_name,
        connection_args={"uri": MILVUS_URI, "token": MILVUS_TOKEN},
        index_params=idx_params,
        search_params=srch_params,
        drop_old=True,
    )
    indexing_time = time.time() - t0
    print(f"  Indexing time : {indexing_time:.2f}s")

    storage = _collection_storage_bytes(collection_name)
    if storage > 0:
        print(f"  Storage size  : {storage / (1024*1024):.2f} MB")
    else:
        print(f"  Storage size  : N/A")

    return {
        "index_type": index_type,
        "num_chunks": len(chunked_docs),
        "indexing_time_s": round(indexing_time, 3),
        "storage_bytes": storage,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark index types on Milvus.")
    parser.add_argument("--papers_dir", type=str, required=True,
                        help="Directory with PDF/TXT papers to use for benchmarking")
    args = parser.parse_args()

    raw_docs = _load_papers(args.papers_dir)

    print(f"\nChunking ({CHUNK_SIZE}/{CHUNK_OVERLAP}) ...")
    chunk_t0 = time.time()
    chunked_docs = chunk_documents(raw_docs, CHUNK_SIZE, CHUNK_OVERLAP)
    chunk_time = time.time() - chunk_t0
    print(f"  {len(chunked_docs)} chunks in {chunk_time:.2f}s")

    print("\nEmbedding (rate-limited) ...")
    embeddings = get_embedding_model()
    texts = [d.page_content for d in chunked_docs]
    embed_t0 = time.time()
    vectors, sleep_time = embed_with_rate_limit(embeddings, texts)
    embedding_time = (time.time() - embed_t0) - sleep_time
    print(f"  Embedding time (net): {embedding_time:.2f}s")

    results: List[Dict[str, Any]] = []
    for idx_type in INDEX_TYPES:
        res = run_benchmark(idx_type, chunked_docs, vectors)
        res["chunk_time_s"] = round(chunk_time, 3)
        res["embedding_time_s"] = round(embedding_time, 3)
        results.append(res)
        time.sleep(3)

    print("\n" + "=" * 70)
    print(f"{'INDEX TYPE':<12} {'CHUNKS':>8} {'CHUNK(s)':>10} {'EMBED(s)':>10} "
          f"{'INDEX(s)':>10} {'STORAGE':>12}")
    print("-" * 70)
    for r in results:
        storage_str = (
            f"{r['storage_bytes']/(1024*1024):.2f} MB"
            if r["storage_bytes"] > 0 else "N/A"
        )
        print(f"{r['index_type']:<12} {r['num_chunks']:>8} "
              f"{r['chunk_time_s']:>10.3f} {r['embedding_time_s']:>10.3f} "
              f"{r['indexing_time_s']:>10.3f} {storage_str:>12}")
    print("=" * 70)

    fastest = min(results, key=lambda x: x["indexing_time_s"])
    print(f"\nFastest indexing: {fastest['index_type']} "
          f"({fastest['indexing_time_s']:.3f}s)")


if __name__ == "__main__":
    main()
