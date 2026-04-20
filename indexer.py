from pathlib import Path
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
import openai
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

    Raises:
        RuntimeError: 索引构建失败，附带具体原因
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    try:
        vector_store = _get_vector_store(persist_dir)
    except chromadb.errors.ChromaError as e:
        raise RuntimeError(f"ChromaDB 初始化失败: {e}\n请检查持久化目录权限和磁盘空间。") from e
    except OSError as e:
        raise RuntimeError(f"无法访问持久化目录 {persist_dir}: {e}") from e

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    node_parser = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    print("正在构建向量索引（首次构建可能需要较长时间）...")
    try:
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            node_parser=node_parser,
            show_progress=True,
        )
    except openai.APIConnectionError as e:
        raise RuntimeError(
            f"网络连接失败，无法访问 Embedding API: {e}\n请检查网络连接和 CF_API_TOKEN 配置。"
        ) from e
    except openai.RateLimitError as e:
        raise RuntimeError(
            f"API 请求频率超限: {e}\n请稍后重试，或检查 Cloudflare 账户配额。"
        ) from e
    except openai.APIStatusError as e:
        raise RuntimeError(
            f"API 返回错误 (状态码 {e.status_code}): {e}\n请检查 API 配置和账户状态。"
        ) from e
    except MemoryError as e:
        raise RuntimeError(
            "内存不足，无法完成索引构建。\n请尝试减少文档数量或缩小 CHUNK_SIZE。"
        ) from e
    except chromadb.errors.ChromaError as e:
        raise RuntimeError(f"ChromaDB 写入失败: {e}\n请检查磁盘空间和持久化目录状态。") from e
    except Exception as e:
        raise RuntimeError(f"索引构建失败: {e}") from e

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
