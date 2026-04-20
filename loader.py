import os
from pathlib import Path
from llama_index.core import Document
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.readers.file import MarkdownReader


SUPPORTED_EXTS = [".md", ".txt"]


def _enrich_metadata(documents: list[Document]) -> list[Document]:
    """为文档列表添加 file_name、file_path、modified_time 元数据。"""
    for doc in documents:
        filepath = doc.metadata.get("filename", doc.doc_id)
        if filepath:
            doc.metadata["file_name"] = Path(filepath).name
            doc.metadata["file_path"] = str(filepath)
            try:
                doc.metadata["modified_time"] = os.path.getmtime(filepath)
            except OSError:
                pass
    return documents


def load_notes(notes_dir: str | Path) -> list[Document]:
    """从指定目录递归加载所有笔记文件，返回 Document 列表。

    支持 .md 和 .txt 格式。Markdown 文件使用 MarkdownReader 解析，
    保留标题层级结构；txt 文件使用默认文本读取器。

    Args:
        notes_dir: 笔记存储目录路径

    Returns:
        包含所有笔记内容的 Document 列表

    Raises:
        FileNotFoundError: 笔记目录不存在
        ValueError: 目录中没有支持的文件
    """
    notes_path = Path(notes_dir)
    if not notes_path.exists():
        raise FileNotFoundError(f"笔记目录不存在: {notes_path}")
    if not notes_path.is_dir():
        raise NotADirectoryError(f"路径不是目录: {notes_path}")

    all_files = []
    for ext in SUPPORTED_EXTS:
        all_files.extend(notes_path.rglob(f"*{ext}"))

    if not all_files:
        raise ValueError(f"目录中没有找到支持的文件 ({', '.join(SUPPORTED_EXTS)}): {notes_path}")

    md_files = [f for f in all_files if f.suffix == ".md"]
    txt_files = [f for f in all_files if f.suffix == ".txt"]
    print(f"发现 {len(md_files)} 个 Markdown 文件, {len(txt_files)} 个文本文件，正在加载...")

    documents = []

    if md_files:
        md_reader = SimpleDirectoryReader(
            input_files=[str(f) for f in md_files],
            filename_as_id=True,
            file_extractor={".md": MarkdownReader()},
        )
        documents.extend(md_reader.load_data())

    if txt_files:
        txt_reader = SimpleDirectoryReader(
            input_files=[str(f) for f in txt_files],
            filename_as_id=True,
        )
        documents.extend(txt_reader.load_data())

    documents = _enrich_metadata(documents)
    print(f"成功加载 {len(documents)} 个文档")
    return documents


def load_notes_from_files(file_paths: list[Path]) -> list[Document]:
    """仅加载指定文件列表中的笔记，用于增量更新。

    Args:
        file_paths: 需要加载的文件路径列表

    Returns:
        包含指定笔记内容的 Document 列表

    Raises:
        ValueError: 文件列表为空
    """
    if not file_paths:
        raise ValueError("文件列表为空")

    valid_files = [f for f in file_paths if f.exists() and f.suffix in SUPPORTED_EXTS]
    if not valid_files:
        raise ValueError(f"没有有效的文件可加载 (支持: {', '.join(SUPPORTED_EXTS)})")

    md_files = [f for f in valid_files if f.suffix == ".md"]
    txt_files = [f for f in valid_files if f.suffix == ".txt"]
    print(f"正在加载 {len(md_files)} 个 Markdown + {len(txt_files)} 个文本文件...")

    documents = []

    if md_files:
        md_reader = SimpleDirectoryReader(
            input_files=[str(f) for f in md_files],
            filename_as_id=True,
            file_extractor={".md": MarkdownReader()},
        )
        documents.extend(md_reader.load_data())

    if txt_files:
        txt_reader = SimpleDirectoryReader(
            input_files=[str(f) for f in txt_files],
            filename_as_id=True,
        )
        documents.extend(txt_reader.load_data())

    documents = _enrich_metadata(documents)
    print(f"成功加载 {len(documents)} 个文档")
    return documents
