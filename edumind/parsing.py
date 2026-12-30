"""统一将各类文档拆成可定位的片段。上传数据只解析，不执行，不按原文件名写盘。"""
import io
import json
import re
import zipfile
from pathlib import Path

TYPES = {".json", ".md", ".txt", ".srt", ".pdf", ".docx"}
MAX_BYTES = 5 * 1024 * 1024
MAX_CHUNKS = 600


def sections(text, fallback):
    """保留标题路径。正文按所在小节切，避免把两张不同商品卡的说明拼成一段。"""
    headings, lines = {}, []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if not match:
            lines.append(line)
            continue
        if lines:
            yield " / ".join(headings.values()) or fallback, "\n".join(lines)
        level = len(match[1])
        headings = {k: v for k, v in headings.items() if k < level}
        headings[level] = match[2].strip()
        lines = []
    if lines:
        yield " / ".join(headings.values()) or fallback, "\n".join(lines)


def _blocks(raw, suffix, stem):
    if suffix == ".pdf":
        from pypdf import PdfReader
        pdf = PdfReader(io.BytesIO(raw))
        if pdf.is_encrypted or len(pdf.pages) > 150:
            raise ValueError("请上传未加密、最多 150 页的文字版 PDF。")
        for i, page in enumerate(pdf.pages, 1):
            yield stem, f"第 {i} 页", page.extract_text() or ""
        return
    if suffix == ".docx":
        from docx import Document
        from docx.table import Table
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if sum(info.file_size for info in archive.infolist()) > 30 * 1024 * 1024:
                raise ValueError("Word 文档解压后不能超过 30 MB。")
        doc = Document(io.BytesIO(raw))
        title = stem
        for i, item in enumerate(doc.iter_inner_content(), 1):
            if isinstance(item, Table):
                for r, row in enumerate(item.rows, 1):
                    yield title, f"第 {i} 段表格第 {r} 行", " / ".join(c.text for c in row.cells)
            elif item.style.name.startswith("Heading"):
                title = item.text or stem
            else:
                yield title, f"第 {i} 段", item.text
        return
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
    if "\x00" in text:
        raise ValueError("请使用 UTF-8 纯文本文件。")
    if suffix == ".srt":
        for cue in re.split(r"\n[ \t]*\n+", text):
            match = re.fullmatch(r"(?:\d+\n)?(\d{1,2}:\d\d:\d\d[.,]\d{3})\s*-->\s*(\d{1,2}:\d\d:\d\d[.,]\d{3})[^\n]*\n(.+)", cue.strip(), re.S)
            if not match:
                raise ValueError("字幕时间轴格式有误，请检查 SRT。")
            yield stem, f"{match[1]} → {match[2]}", match[3]
    elif suffix == ".json":
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
        for i, row in enumerate(records, 1):
            if isinstance(row, str):
                row = {"text": row}
            if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"JSON 第 {i} 条缺少非空的 text 字段。")
            yield str(row.get("title") or stem), f"记录 {row.get('id', i)}", row["text"]
    else:
        for i, (title, body) in enumerate(sections(text, stem), 1):
            yield title, f"第 {i} 节", body


def split_text(text, size=480, overlap=60):
    """长段优先在句末截断，保留少量重叠。短段完整保留。"""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            tail = max(text.rfind(stop, start + size // 2, end) for stop in "。！？\n")
            if tail >= 0:
                end = tail + 1
        yield text[start:end].strip()
        if end == len(text):
            break
        start = end - overlap


def parse(name: str, raw: bytes) -> list[dict]:
    suffix = Path(name).suffix.lower()
    if suffix not in TYPES:
        raise ValueError("支持 MD、TXT、JSON、SRT、PDF 和 DOCX。")
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("文件不能为空，最大 5 MB。")
    result = []
    try:
        for title, location, body in _blocks(raw, suffix, Path(name).stem):
            for piece in split_text(body.strip()):
                if not piece:
                    continue
                result.append(dict(title=title[:150], location=location[:90], text=piece))
                if len(result) > MAX_CHUNKS:
                    raise ValueError("单份资料超过 600 个片段，请拆分后再上传。")
    except UnicodeError:
        raise ValueError("请将文本保存为 UTF-8 后再上传。") from None
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("JSON 格式有误，请检查文件。") from None
    except ValueError:
        raise
    except Exception:
        raise ValueError("文件解析失败，请检查格式和内容是否完整。") from None
    if not result:
        raise ValueError("未提取到文字，扫描件请先进行文字识别。")
    return result
