import hashlib
import json
import os
from pathlib import Path
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
import openai
import config
from logger import get_logger

log = get_logger("indexer")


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


def _get_manifest_path(persist_dir: Path) -> Path:
    """获取索引清单文件路径。"""
    return persist_dir / "manifest.json"


def _get_meta_path(persist_dir: Path) -> Path:
    """获取索引元数据文件路径。"""
    return persist_dir / "index_meta.json"


def _save_index_meta(persist_dir: Path) -> None:
    """保存索引元数据（Embedding 模型名等）。"""
    meta_path = _get_meta_path(persist_dir)
    meta = {"embedding_model": config.EMBEDDING_MODEL}
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except OSError as e:
        log.debug("保存索引元数据失败: %s", e)


def check_embedding_changed(persist_dir: Path | None = None) -> bool:
    """检查 Embedding 模型是否与索引构建时不同。

    Returns:
        True 表示模型已变更，需要重建索引
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR
    meta_path = _get_meta_path(persist_dir)
    if not meta_path.exists():
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("embedding_model") != config.EMBEDDING_MODEL
    except (json.JSONDecodeError, OSError):
        return False


def _compute_file_md5(filepath: str | Path) -> str:
    """计算文件的 MD5 哈希值。"""
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def _to_relative_path(filepath: str | Path) -> str:
    """将绝对路径转换为相对于 BASE_DIR 的相对路径。"""
    try:
        return str(Path(filepath).relative_to(config.BASE_DIR)).replace("\\", "/")
    except ValueError:
        return str(filepath).replace("\\", "/")


def _to_absolute_path(rel_path: str) -> str:
    """将相对路径转换为绝对路径。"""
    p = Path(rel_path)
    if p.is_absolute():
        return str(p)
    return str(config.BASE_DIR / p)


def _load_manifest(persist_dir: Path) -> dict[str, str]:
    """加载索引清单（相对路径 -> MD5 哈希 映射）。

    自动将旧版绝对路径 key 迁移为相对路径。
    """
    manifest_path = _get_manifest_path(persist_dir)
    if not manifest_path.exists():
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}

    migrated = {}
    need_save = False
    for key, value in raw.items():
        new_key = _to_relative_path(key) if Path(key).is_absolute() else key
        if new_key != key:
            need_save = True
        migrated[new_key] = value

    if need_save:
        _save_manifest(persist_dir, migrated)

    return migrated


def _save_manifest(persist_dir: Path, manifest: dict[str, str]) -> None:
    """保存索引清单。"""
    manifest_path = _get_manifest_path(persist_dir)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def detect_changes(
    notes_dir: Path, persist_dir: Path | None = None
) -> tuple[list[Path], list[str]]:
    """检测笔记目录中新增/修改/删除的文件。

    Args:
        notes_dir: 笔记目录
        persist_dir: 索引持久化目录

    Returns:
        (changed_files, deleted_paths) 元组
        - changed_files: 新增或修改的文件路径列表
        - deleted_paths: 已删除的文件路径列表
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    manifest = _load_manifest(persist_dir)
    current_files = {}
    for ext in [".md", ".txt", ".pdf"]:
        for note_file in notes_dir.rglob(f"*{ext}"):
            try:
                current_files[_to_relative_path(note_file)] = _compute_file_md5(note_file)
            except OSError:
                continue

    changed_files = []
    for rel_path, file_hash in current_files.items():
        if rel_path not in manifest or manifest[rel_path] != file_hash:
            changed_files.append(Path(_to_absolute_path(rel_path)))

    deleted_paths = [_to_absolute_path(p) for p in manifest if p not in current_files]

    return changed_files, deleted_paths


def _delete_docs_by_filepaths(
    persist_dir: Path, filepaths: list[str]
) -> None:
    """从 Chroma 中删除指定文件路径对应的文档。"""
    if not filepaths:
        return

    chroma_client = _get_chroma_client(persist_dir)
    try:
        collection = chroma_client.get_collection("notes_collection")
    except chromadb.errors.ChromaError as e:
        log.error("获取 Chroma 集合失败: %s", e)
        return
    except ValueError as e:
        log.error("集合参数错误: %s", e)
        return

    for filepath in filepaths:
        try:
            results = collection.get(
                where={"file_path": filepath},
                include=["metadatas"],
            )
            if results and results["ids"]:
                collection.delete(ids=results["ids"])
        except chromadb.errors.ChromaError as e:
            log.warning("删除文档失败 (ChromaDB 错误) [%s]: %s", filepath, e)
        except ValueError as e:
            log.warning("删除文档失败 (参数错误) [%s]: %s", filepath, e)


def build_index(
    documents, persist_dir: Path | None = None, rebuild: bool = True
) -> VectorStoreIndex:
    """从文档列表构建向量索引并持久化到 Chroma。

    Args:
        documents: LlamaIndex Document 列表
        persist_dir: Chroma 持久化目录，默认使用 config.CHROMA_DIR
        rebuild: 是否全量重建（True=清空后重建，False=增量追加）

    Returns:
        构建完成的 VectorStoreIndex

    Raises:
        RuntimeError: 索引构建失败，附带具体原因
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    if rebuild:
        try:
            chroma_client = _get_chroma_client(persist_dir)
            try:
                chroma_client.delete_collection("notes_collection")
            except Exception as e:
                log.debug("删除旧集合失败（可能不存在）: %s", e)
        except (chromadb.errors.ChromaError, OSError) as e:
            raise RuntimeError(f"清空旧索引失败: {e}") from e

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

    action = "全量重建" if rebuild else "增量更新"
    log.info("正在构建向量索引（%s）...", action)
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

    if rebuild:
        manifest = {}
    else:
        manifest = _load_manifest(persist_dir)
    for doc in documents:
        filepath = doc.metadata.get("file_path", "")
        if filepath:
            try:
                manifest[_to_relative_path(filepath)] = _compute_file_md5(filepath)
            except OSError:
                pass
    _save_manifest(persist_dir, manifest)

    log.info("索引构建完成，已持久化到 %s", persist_dir)
    _save_index_meta(persist_dir)

    try:
        from query import invalidate_topics_cache
        invalidate_topics_cache()
    except ImportError:
        pass

    return index


def incremental_update(notes_dir: Path, persist_dir: Path | None = None) -> VectorStoreIndex | None:
    """增量更新索引：仅处理新增/修改/删除的文件。

    Args:
        notes_dir: 笔记目录
        persist_dir: 索引持久化目录

    Returns:
        更新后的 VectorStoreIndex，无变更时返回 None
    """
    if persist_dir is None:
        persist_dir = config.CHROMA_DIR

    changed_files, deleted_paths = detect_changes(notes_dir, persist_dir)

    if not changed_files and not deleted_paths:
        log.info("笔记无变更，索引已是最新。")
        return None

    log.info("检测到变更: %d 个文件新增/修改, %d 个文件删除", len(changed_files), len(deleted_paths))

    if deleted_paths:
        log.info("正在删除 %d 个已移除文件的索引...", len(deleted_paths))
        _delete_docs_by_filepaths(persist_dir, deleted_paths)
        manifest = _load_manifest(persist_dir)
        for filepath in deleted_paths:
            manifest.pop(_to_relative_path(filepath), None)
        _save_manifest(persist_dir, manifest)

    if changed_files:
        from loader import load_notes_from_files
        log.info("正在索引 %d 个变更文件...", len(changed_files))
        changed_docs = load_notes_from_files(changed_files)
        if changed_docs:
            index = build_index(changed_docs, persist_dir, rebuild=False)
            return index

    return load_index(persist_dir)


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

    if check_embedding_changed(persist_dir):
        log.warning(
            "Embedding 模型已变更（索引: 旧模型 → 当前: %s），建议运行 --rebuild 重建索引",
            config.EMBEDDING_MODEL,
        )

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
        log.info("已加载现有索引（包含 %d 条记录）", collection.count())
        return index
    except Exception as e:
        log.error("加载索引失败: %s", e)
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
    except Exception as e:
        log.debug("获取索引统计失败: %s", e)
        return {"exists": False, "count": 0}
