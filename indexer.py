from pathlib import Path
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
import config


def _get_chroma_client(persist_dir: Path) -> chromadb.PersistentClient:
    """获取或创建 Chroma 持久化客户端。"""
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def _get_vector_store(persist_dir: Path) -> ChromaVectorStore:
    """创建 ChromaVectorStore 实例。"""
    chroma_client = _get_chroma_client(persist_dir)
    chroma_collection = chroma_client.get_or_create_collection(
        "notes_collection",
        metadata={"hnsw:space": "cosine"},
    )
    return ChromaVectorStore(chroma_collection=chroma_collection)


def build_index(documents, persist_dir: Path | None = None) -> VectorStoreIndex:
    """从文档列表构建向量索引并持久化到 Chroma。

    Args:
        documents: LlamaIndex Document 列表
        persist_dir: Chroma 持久化目录，默认使用 config.CHROMA_DIR

    Returns:
        构建完成的 VectorStoreIndex
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    vector_store = _get_vector_store(persist_dir)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    node_parser = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    print("正在构建向量索引（首次构建可能需要较长时间）...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        node_parser=node_parser,
        show_progress=True,
    )
    print(f"索引构建完成，已持久化到 {persist_dir}")
    return index


def load_index(persist_dir: Path | None = None) -> VectorStoreIndex | None:
    """从 Chroma 持久化目录加载已有索引。

    Args:
        persist_dir: Chroma 持久化目录，默认使用 config.CHROMA_DIR

    Returns:
        加载的 VectorStoreIndex，如果不存在则返回 None
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    if not persist_dir.exists():
        return None

    try:
        vector_store = _get_vector_store(persist_dir)
        chroma_client = _get_chroma_client(persist_dir)
        collection = chroma_client.get_collection("notes_collection")
        if collection.count() == 0:
            return None

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
        )
        print(f"已加载现有索引（包含 {collection.count()} 条记录）")
        return index
    except Exception as e:
        print(f"加载索引失败: {e}")
        return None


def get_index_stats(persist_dir: Path | None = None) -> dict:
    """获取索引统计信息。

    Args:
        persist_dir: Chroma 持久化目录

    Returns:
        包含记录数等统计信息的字典
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    if not persist_dir.exists():
        return {"exists": False, "count": 0}

    try:
        chroma_client = _get_chroma_client(persist_dir)
        collection = chroma_client.get_collection("notes_collection")
        return {"exists": True, "count": collection.count()}
    except Exception:
        return {"exists": False, "count": 0}
