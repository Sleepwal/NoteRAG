import os
import re
from pathlib import Path
from llama_index.core import Document
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.readers.file import MarkdownReader, PDFReader
from logger import get_logger

log = get_logger("loader")

SUPPORTED_EXTS = [".md", ".txt", ".pdf"]


def preprocess_content(text: str) -> str:
    """预处理 Markdown 内容，清洗干扰检索的格式元素。

    - 代码块：保留语言标记，去除行号
    - 表格：转换为结构化文本描述
    - 链接：保留文本，去除 URL
    - 图片：保留 alt 文本，去除路径
    """
    text = re.sub(
        r"!\[([^\]]*)\]\([^\)]+\)",
        r"[图片: \1]",
        text,
    )

    text = re.sub(
        r"\[([^\]]+)\]\([^\)]+\)",
        r"\1",
        text,
    )

    def _clean_code_block(match):
        lang = match.group(1) or ""
        code = match.group(2)
        lines = code.split("\n")
        cleaned = []
        for line in lines:
            stripped = re.sub(r"^\s*\d+[|│]\s*", "", line)
            cleaned.append(stripped)
        return f"```{lang}\n" + "\n".join(cleaned) + "\n```"

    text = re.sub(
        r"```(\w*)\n(.*?)```",
        _clean_code_block,
        text,
        flags=re.DOTALL,
    )

    def _table_to_text(match):
        table = match.group(0)
        rows = [line.strip() for line in table.split("\n") if line.strip() and not re.match(r"^[\s|:-]+$", line)]
        if len(rows) < 2:
            return table
        headers = [c.strip() for c in rows[0].split("|") if c.strip()]
        result_parts = ["表格:"]
        for row in rows[1:]:
            cells = [c.strip() for c in row.split("|") if c.strip()]
            if len(cells) == len(headers):
                pairs = [f"{h}={c}" for h, c in zip(headers, cells)]
                result_parts.append(", ".join(pairs))
            else:
                result_parts.append(" | ".join(cells))
        return "\n".join(result_parts)

    text = re.sub(
        r"(\|[^\n]+\|\n)(\|[\s:-]+\|\n)((?:\|[^\n]+\|\n?)+)",
        _table_to_text,
        text,
    )

    return text


def _extract_source_filepath(doc: Document) -> str:
    """从文档元数据中提取原始文件路径（去除 MarkdownReader 产生的 _part_N 后缀）。"""
    filepath = doc.metadata.get("filename", doc.doc_id)
    if filepath:
        filepath = re.sub(r"_part_\d+$", "", filepath)
    return str(filepath) if filepath else ""


def _enrich_metadata(documents: list[Document]) -> list[Document]:
    """为文档列表添加 file_name、file_path、modified_time 元数据，并预处理内容。"""
    for doc in documents:
        filepath = _extract_source_filepath(doc)
        if filepath:
            doc.metadata["file_name"] = Path(filepath).name
            doc.metadata["file_path"] = filepath
            try:
                doc.metadata["modified_time"] = os.path.getmtime(filepath)
            except OSError:
                pass
        if doc.text and not filepath.lower().endswith(".pdf"):
            doc.set_content(preprocess_content(doc.text))
    return documents


def load_notes(notes_dir: str | Path) -> list[Document]:
    """从指定目录递归加载所有笔记文件，返回 Document 列表。

    支持 .md 和 .txt 格式。Markdown 文件使用 MarkdownReader 解析，
    保留标题层级结构；txt 文件使用默认文本读取器。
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
    pdf_files = [f for f in all_files if f.suffix == ".pdf"]
    log.info("发现 %d 个 Markdown 文件, %d 个文本文件, %d 个 PDF 文件，正在加载...", len(md_files), len(txt_files), len(pdf_files))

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

    if pdf_files:
        pdf_reader = SimpleDirectoryReader(
            input_files=[str(f) for f in pdf_files],
            filename_as_id=True,
            file_extractor={".pdf": PDFReader()},
        )
        documents.extend(pdf_reader.load_data())

    documents = _enrich_metadata(documents)
    log.info("成功加载 %d 个文档", len(documents))
    return documents


def load_notes_from_files(file_paths: list[Path]) -> list[Document]:
    """仅加载指定文件列表中的笔记，用于增量更新。"""
    if not file_paths:
        raise ValueError("文件列表为空")

    valid_files = [f for f in file_paths if f.exists() and f.suffix in SUPPORTED_EXTS]
    if not valid_files:
        raise ValueError(f"没有有效的文件可加载 (支持: {', '.join(SUPPORTED_EXTS)})")

    md_files = [f for f in valid_files if f.suffix == ".md"]
    txt_files = [f for f in valid_files if f.suffix == ".txt"]
    pdf_files = [f for f in valid_files if f.suffix == ".pdf"]
    log.info("正在加载 %d 个 Markdown + %d 个文本 + %d 个 PDF 文件...", len(md_files), len(txt_files), len(pdf_files))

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

    if pdf_files:
        pdf_reader = SimpleDirectoryReader(
            input_files=[str(f) for f in pdf_files],
            filename_as_id=True,
            file_extractor={".pdf": PDFReader()},
        )
        documents.extend(pdf_reader.load_data())

    documents = _enrich_metadata(documents)
    log.info("成功加载 %d 个文档", len(documents))
    return documents
