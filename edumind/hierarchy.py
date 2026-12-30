"""从已授权的原文片段生成检索子块。存储、引用和模型看到的都是原来的父块。"""
import re


_SIZE = 180
_OVERLAP = 24


def needs_split(parents):
    """没有长片段时直接复用问题向量检索结果和原始点 ID。"""
    return any(len(c["text"]) > _SIZE for c in parents)


# 标点后的引号留在句内。英文句点只在词尾断句，不能拆开小数。
_SENTENCE = re.compile(r"""(?:\n+|[。！？!?]+[”’」』"']*|\.[”’"']*(?=\s|$))""")
_CLAUSE = re.compile(r"[,，;；、：:\s]+")
_TOKEN = re.compile(r"[\dA-Za-zＡ-Ｚａ-ｚ]+(?:[._\-．－][\dA-Za-zＡ-Ｚａ-ｚ]+)*")


def _spans(text):
    """返回半开区间，绝不跨原来的标题、页、字幕或文件边界。"""
    # 不在 SQ-M06、0.75 等短词元内部切开。极长连续串仍要允许滑窗前进。
    protected = set()
    for token in _TOKEN.finditer(text):
        if token.end() - token.start() <= _SIZE:
            protected.update(range(token.start() + 1, token.end()))
    start = last_end = 0
    while start < len(text):
        end = min(start + _SIZE, len(text))
        if end < len(text):
            # 从窗口后半段找最后一个句末，其次尝试分句和词间空白。
            # 额外读一个字符，避免把窗口右边缘误作英文句尾。
            for pattern in (_SENTENCE, _CLAUSE):
                cut = None
                for match in pattern.finditer(text, start + _SIZE // 2, end + 1):
                    if match.end() > end:
                        break
                    cut = match.end()
                if cut is not None:
                    end = cut
                    break
            while end in protected:
                end -= 1
        # 一整段长编号可能恰好放不进带重叠的窗口，跳过完全重复的尾部。
        if end <= last_end:
            start = last_end
            continue
        last_end = end
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        # 如果避让长编号造成上个窗口很短，必须停止回退，保证下一轮前进。
        start = end - _OVERLAP if end - start > _OVERLAP else end
        while start in protected:
            start += 1


def _child_id(key, start, end):
    return f"{key}:child:{start}:{end}"


def child_chunks(parents: list[dict]) -> list[dict]:
    """导入时二次切分。短片段沿用旧 ID、正文和原有的向量缓存键。"""
    children = []
    for parent in parents:
        text = parent["text"]
        if len(text) <= _SIZE:
            children.append(parent.copy())
            continue
        key = parent["id"]
        for start, end in _spans(text):
            children.append(dict(parent, id=_child_id(key, start, end), parent_id=key,
                                 start=start, end=end, text=text[start:end]))
    return children


def collapse(ranked: list[dict], parents: list[dict], limit: int) -> list[dict]:
    """同一父块只取排名最高的一次命中，恢复当前版本完整的引用与上下文。"""
    if limit <= 0:
        return []
    allowed = {p["id"]: p for p in parents}
    result = []
    for hit in ranked:
        key = hit.get("parent_id", hit.get("id"))
        parent = allowed.get(key)
        if parent is None:
            continue
        # 不将排名结果自己的正文、标题或其他字段直接转发给模型。
        row = dict(parent, score=hit["score"])
        if "parent_id" in hit:
            start, end = hit.get("start"), hit.get("end")
            if not (isinstance(start, int) and isinstance(end, int)
                    and 0 <= start < end <= len(parent["text"])
                    and hit["id"] == _child_id(key, start, end)):
                continue
            row["matched_text"] = parent["text"][start:end]
        result.append(row)
        del allowed[key]
        if len(result) == limit:
            break
    return result
