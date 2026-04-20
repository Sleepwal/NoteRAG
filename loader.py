import os
from pathlib import Path
from llama_index.core import Document
from llama_index.core.readers import SimpleDirectoryReader


def load_notes(notes_dir: str | Path) -> list[Document]:
    """从指定目录递归加载所有 .md 笔记文件，返回 Document 列表。

    Args:
        notes_dir: 笔记存储目录路径

    Returns:
        包含所有笔记内容的 Document 列表

    Raises:
        FileNotFoundError: 笔记目录不存在
        ValueError: 目录中没有 .md 文件
    """
    notes_path = Path(notes_dir)
    if not notes_path.exists():
        raise FileNotFoundError(f"笔记目录不存在: {notes_path}")
    if not notes_path.is_dir():
        raise NotADirectoryError(f"路径不是目录: {notes_path}")

    md_files = list(notes_path.rglob("*.md"))
    if not md_files:
        raise ValueError(f"目录中没有找到 .md 文件: {notes_path}")

    print(f"发现 {len(md_files)} 个 Markdown 文件，正在加载...")

    reader = SimpleDirectoryReader(
        input_dir=str(notes_path),
        input_files=None,
        recursive=True,
        required_exts=[".md"],
        filename_as_id=True,
    )

    documents = reader.load_data()

    for doc in documents:
        filepath = doc.metadata.get("filename", doc.doc_id)
        if filepath:
            doc.metadata["file_name"] = Path(filepath).name
            doc.metadata["file_path"] = str(filepath)
            try:
                doc.metadata["modified_time"] = os.path.getmtime(filepath)
            except OSError:
                pass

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

    valid_files = [f for f in file_paths if f.exists() and f.suffix == ".md"]
    if not valid_files:
        raise ValueError("没有有效的 .md 文件可加载")

    print(f"正在加载 {len(valid_files)} 个变更文件...")

    reader = SimpleDirectoryReader(
        input_files=[str(f) for f in valid_files],
        filename_as_id=True,
    )

    documents = reader.load_data()

    for doc in documents:
        filepath = doc.metadata.get("filename", doc.doc_id)
        if filepath:
            doc.metadata["file_name"] = Path(filepath).name
            doc.metadata["file_path"] = str(filepath)
            try:
                doc.metadata["modified_time"] = os.path.getmtime(filepath)
            except OSError:
                pass

    print(f"成功加载 {len(documents)} 个文档")
    return documents
