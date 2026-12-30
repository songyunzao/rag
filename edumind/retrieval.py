"""无网络也能运行的中文检索。输入必须是调用方已经按权限和版本过滤的片段。"""

import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from heapq import nsmallest

# 编号不能拆成一堆单字，否则 SQ-M06 和 SQ-S06 会因为共享前后缀而混淆。
_WORD = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u3400-\u9fff]+")
_CODE = re.compile(r"\b[a-z]+(?:[-_][a-z0-9]+)*[-_][a-z]*\d+[a-z0-9]*\b", re.ASCII)
_COURSE = re.compile(r"数学|科学|英语|语文|物理|化学|生物|地理|历史|编程|美术|音乐")
_PLAN = re.compile(r"半年卡|体验卡|季度卡|年卡|月卡|季卡|周卡")
_FRACTION = re.compile(r"[一二三四五六七八九十百]+分之[一二三四五六七八九十百]+")
_DECIMAL = re.compile(r"(?<!\d)\d+\.\d+(?!\d)")
_PRICE = re.compile(r"多少[钱元]|价格|费用|售价|价钱|定价|收费|怎么卖|\d+\s*元")
_COMPARE = re.compile(r"两(种|个|款|张|者)|对比|区别|差别|不同|比较")
# 全局同义词尽量少。对正文和问题执行完全相同的归一化，避免词表只对一侧生效。
_ALIASES = {
    "价格": ("多少钱", "多少元", "售价", "价钱", "定价", "怎么卖", "费用"),
    "答疑": ("解答疑问", "解疑"),
    "月度": ("每个月", "每月"),
    "有效期": ("有效时长", "有效期限", "多久有效", "有效多久", "能用多久"),
    "播放": ("看课", "观看", "听课"),
    "登录": ("登陆",), "账号": ("帐号",),
    "购买": ("买了", "买的", "下单"),
    "退款": ("退费", "退钱", "退订", "退货", "退课", "退掉", "能退", "可以退"),
    "邮寄": ("快递", "寄送", "包邮"),
    "灭绝": ("灭亡",), "融化": ("熔化", "融解"),
    "离线": ("断着网", "没联网", "断网", "无网络"),
    "续播": ("接着播放", "继续播放", "接着看", "往下看"),
    "字号": ("文字大小", "字体大小", "字体尺寸"),
    "星期": ("礼拜",),
}
_FILLER = re.compile(
    r"请问|请告诉我|请帮我|能不能|可不可以|可以|为什么|怎么|如何|是什么|什么|有没有|是不是|"
    r"在哪一?[课节集章](?:课)?|哪一?[课节集章](?:课)?|哪里|在哪|什么时候|讲了|讲过|提到|包含|支持|包括|这两种|区别|"
    r"现在|昨天|今天|一下|关于|还有|以及|还是|都是|[吗呢呀啊吧的和与了我]"
)


def _clean(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip().lower()


def _normal(s: str) -> str:
    s = _clean(s)
    for word, synonyms in _ALIASES.items():
        for synonym in synonyms:
            s = s.replace(synonym, word)
    return s


def rewrite(question: str, previous_question: str = "") -> str:
    """只给明显的追问补主语，不把上一轮的模型回答当成可检索事实。"""
    q, prev = question.strip(), previous_question.strip()
    if not q or not prev or _CODE.search(_clean(q)):
        return q
    if not (re.search(r"^(那|它|这|两|如果|还有|再问)|呢[?？]?$", q)
            or _PLAN.search(q) or re.search(r"多少钱|多久|答疑|有效期|区别|售价|价格|多少天", q)):
        return q
    # 如“数学年卡多少钱”后追问“那半年呢”，保留课程、价格，将年卡替换为半年卡。
    if _PLAN.search(prev):
        q = re.sub(r"半年(?!卡)(?=呢|的|多少钱|[?？]|$)", "半年卡", q)
    current, prior = _COURSE.findall(q), _COURSE.findall(prev)
    plans, old = _PLAN.findall(q), _PLAN.findall(prev)
    terms = []
    if not current and prior and (plans or old):
        terms.append(prior[-1])
    if _COMPARE.search(q) and old:
        terms.extend(x for x in old if x not in plans)
    elif not plans and old and (current or not prior or terms):
        terms.append(old[-1])
    elif not current and not plans and not old:
        terms.extend(_CODE.findall(_clean(prev)))
    if not terms and not plans and not current and re.match(r"^(它|这两|那它)", q):
        terms.append(prev[-80:].rstrip("？?"))
    if (plans or current) and _PRICE.search(prev) and not _PRICE.search(q):
        if re.fullmatch(r"(那|换成)?(呢|的呢|呢吗)?[?？]?", _PLAN.sub("", _COURSE.sub("", q))):
            terms.append("价格")
    return " ".join(dict.fromkeys(terms + [q]))


def _terms(text: str, vector: bool = False) -> Counter:
    """中文用相邻双字，不依赖分词词典。向量通道加入单字以容忍用词变化。"""
    tokens = Counter()
    for word in _WORD.findall(text):
        if word.isascii():
            tokens[word] += 1
            continue
        if vector or len(word) == 1:
            tokens.update(word)
        tokens.update(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


def _normalized_vector(counts, idf):
    values = {t: (1 + math.log(freq)) * idf[t] for t, freq in counts.items() if t in idf}
    norm = math.hypot(*values.values()) or 1
    return {t: w / norm for t, w in values.items()}


def _passage(row):
    return _normal(f"{row.get('title', '')} {row.get('location', '')} {row['text']}")


class IndexedChunks(Sequence):
    """导入时为同一授权范围建立倒排表。顺序与原片段一致，命中后仍使用原始 ID。"""

    def __init__(self, rows, *, _source=None):
        self._rows = tuple(rows)
        self.positions = {c["id"]: i for i, c in enumerate(self._rows)}
        if len(self.positions) != len(self._rows):
            raise ValueError("检索片段 ID 重复")
        if _source is None:
            self.docs = tuple(_passage(c) for c in self._rows)
            self._courses = tuple(tuple(_COURSE.findall(text)) for text in self.docs)
            self._bm = defaultdict(dict)
            self._lengths = []
            for i, text in enumerate(self.docs):
                counts = _terms(text)
                self._lengths.append(counts.total())
                for term, freq in counts.items():
                    self._bm[term][i] = freq
            self._original = None
            self._build_vectors()
        else:
            # 仅用于受限的单门字幕课 BM25 补查。沿用同一快照的词频和原文，
            # 当前集合的文档频率只需在问题词的倒排记录中统计。
            source_ids = [_source.positions[row["id"]] for row in self._rows]
            self._rows = tuple(_source[i] for i in source_ids)
            self.docs = tuple(_source.docs[i] for i in source_ids)
            self._courses = tuple(_source._courses[i] for i in source_ids)
            self._lengths = [_source._lengths[i] for i in source_ids]
            self._bm = _source._bm
            self._original = tuple(_source._original[i] if _source._original is not None else i
                                   for i in source_ids)
        avg_len = sum(self._lengths) / len(self) if self else 0
        self._penalty = tuple(1.5 * (0.25 + 0.75 * n / (avg_len or 1)) for n in self._lengths)
        self.subjects = {s for topics in self._courses for s in topics}
        subtitles = [row for row in self._rows if row.get("name", "").lower().endswith(".srt")]
        self._subtitles = None if len(subtitles) == len(self) else self.subset(subtitles)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._rows[index]

    @property
    def subtitles(self):
        return self if self._subtitles is None else self._subtitles

    def subset(self, rows):
        """给 BM25 字幕补查生成小范围视图，不重新分词，也不扩大权限。"""
        return IndexedChunks(rows, _source=self)

    def _build_vectors(self):
        # 本地 TF-IDF 是云端不可用时的后备路径。词权重也在导入时准备。
        vectors = [_terms(text, True) for text in self.docs]
        df = Counter(t for counts in vectors for t in counts)
        self._idf = {t: 1 + math.log((1 + len(self)) / (1 + n)) for t, n in df.items()}
        self._vectors = defaultdict(list)
        for i, counts in enumerate(vectors):
            for pos, (t, weight) in enumerate(_normalized_vector(counts, self._idf).items()):
                self._vectors[t].append((i, pos, weight))

    def bm25(self, terms):
        parts = defaultdict(list)
        for t in terms:
            postings = self._bm.get(t)
            if not postings:
                continue
            if self._original is not None:
                postings = {i: postings[j] for i, j in enumerate(self._original) if j in postings}
            df = len(postings)
            idf = math.log1p((len(self) - df + 0.5) / (df + 0.5))
            for i, freq in postings.items():
                parts[i].append(idf * (2.5 * freq) / (freq + self._penalty[i]))
        return {i: sum(values) for i, values in parts.items()}

    def tfidf(self, question):
        if self._original is not None:
            raise ValueError("字幕补查视图仅用于 BM25")
        query = _normalized_vector(_terms(question, True), self._idf)
        parts = defaultdict(list)
        for term, weight in query.items():
            for i, position, value in self._vectors[term]:
                parts[i].append((position, weight * value))
        # 保持原向量点积的求和顺序，避免浮点舍入改变并列名次。
        return {i: sum(v for _, v in sorted(values)) for i, values in parts.items()}


def _scores(question: str, passages: list[str], vector: bool) -> list[float]:
    docs = [_terms(text, vector) for text in passages]
    query = _terms(question, vector)
    n = len(docs)
    df = Counter(term for doc in docs for term in doc)
    avg_len = sum(doc.total() for doc in docs) / n or 1
    if vector:
        # 本地向量是稀疏字符 TF-IDF，并不声称理解语义。云端余弦可替换此路。
        idf = {term: 1 + math.log((1 + n) / (1 + freq)) for term, freq in df.items()}

        qvec = _normalized_vector(query, idf)
        return [sum(qvec.get(t, 0) * w for t, w in _normalized_vector(doc, idf).items()) for doc in docs]

    # BM25：稀有词贡献更大，长度归一化避免长文仅靠重复提词排到前面。
    idf = {t: math.log1p((n - df[t] + 0.5) / (df[t] + 0.5)) for t in query}
    values = []
    for doc in docs:
        length_penalty = 1.5 * (0.25 + 0.75 * doc.total() / avg_len)
        values.append(sum(idf[t] * (2.5 * doc[t]) / (doc[t] + length_penalty) for t in query if t in doc))
    return values


def _ranks(values: dict[int, float], limit: int) -> dict[int, int]:
    # 倒排表的遍历顺序取决于问题词，分数相同时必须按原文位置排。
    order = nsmallest(limit, (i for i, v in values.items() if v > 0), key=lambda i: (-values[i], i))
    return {i: place for place, i in enumerate(order, 1)}


def _personal(q: str) -> bool:
    # 资料库只能解释规则。查询真实订单状态、账号余额或是否开通应交给业务系统。
    return bool(re.search(
        r"(我|本人|帮忙查|帮查|查一下|查询).{0,30}(开通了?吗|开通没|是否开通|到账了吗|"
        r"剩[下余]?多少|还剩几|什么时候到期|到期了吗|退款进度|订单状态|订单号|支付成功了吗)"
        r"|我的(订单|余额|账号状态|购买记录|支付记录)", q
    ))


def _required_fields(q: str) -> list[str]:
    """查具体数值、日程或设置项时，命中主题不等于找到了用户追问的属性。"""
    fields = []
    unit = re.search(r"(?:多少|几)\s*(千米|公里|厘米|毫米|米|公斤|千克|克|千瓦|瓦|摄氏度|毫升|升|分钟|小时|秒)", q)
    if unit:
        fields.append({"公里": "公里|千米|km", "千米": "公里|千米|km",
                       "千克": "千克|公斤|kg", "公斤": "千克|公斤|kg",
                       "瓦": r"瓦|[0-9]\s*w\b", "摄氏度": "摄氏度|°c"}.get(unit[1], unit[1]))
    if re.search(r"(星期|周)[一二三四五六日天几]", q):
        fields.append(r"(星期|周)[一二三四五六日天]")
    for attribute in ("字号", "分辨率", "屏幕亮度", "字体颜色", "客服电话", "邮箱地址"):
        if attribute in q:
            fields.append(attribute)
    return fields


def rank(query: str, chunks: list[dict] | IndexedChunks, method: str = "hybrid", top_k: int = 5,
         semantic: dict[str, float] | None = None, *, take: int | None = None,
         trace: dict | None = None) -> list[dict]:
    """返回附加 score 的片段副本。三种算法的分值尺度不同，跨算法应比较名次。"""
    if method not in {"bm25", "vector", "hybrid"}:
        raise ValueError("未知的检索方法")
    q = _normal(query)
    if not q or not chunks or top_k <= 0 or _personal(q):
        return []
    # 教学资料不能代替实时查询，避免“天气”一词召回观测日记并被当作当前天气。
    if re.search(r"(今天|明天|最近|现在|实时|当前).{0,8}(天气|气温|股价|汇率|比分)", q):
        return []
    cleaned = _FILLER.sub(" ", q)
    terms = _terms(cleaned)
    if not terms:
        return []
    # 用元数据补充标题和章节名，文件名不参与匹配，避免误搜到上传文件的扩展名。
    index = chunks if isinstance(chunks, IndexedChunks) else None
    docs = index.docs if index else [_passage(c) for c in chunks]

    def record(stage, started, count):
        if trace is not None:
            # 云向量检索在上层完成，这里只补上分数映射和排名耗时。补查不传主问题的 trace。
            ms = (time.perf_counter() - started) * 1000
            trace[stage + "_ms"] = round(trace.get(stage + "_ms", 0) + ms, 2)
            trace[stage + "_hits"] = count

    # 各路计数取排名截断后的正分候选，空路仍参与计算原有 RRF 分母。
    depth = max(20, top_k * 4)
    ranks = []
    # 关键词统计保留中文相邻关系；先去掉问题中的语气词，避免大量无意义命中。
    bm = vec = None
    if method != "vector":
        started = time.perf_counter()
        bm = index.bm25(terms) if index else dict(enumerate(_scores(cleaned, docs, False)))
        ranks.append(_ranks(bm, depth))
        record("keyword", started, len(ranks[-1]))
    if method != "bm25":
        started = time.perf_counter()
        if semantic is None:
            vec = index.tfidf(cleaned) if index else dict(enumerate(_scores(cleaned, docs, True)))
        elif index:
            vec = {index.positions[k]: score for k, score in semantic.items() if k in index.positions}
        else:
            vec = {i: semantic.get(c["id"], 0.0) for i, c in enumerate(chunks)}
        ranks.append(_ranks(vec, depth))
        record("vector", started, len(ranks[-1]))
    started = time.perf_counter()
    candidates = sorted(set().union(*ranks))
    codes = set(_CODE.findall(q))
    subjects, plans = set(_COURSE.findall(q)), set(_PLAN.findall(q))
    if re.search("试听|试用|试试", q):
        plans.add("体验卡")
    fractions = set(_FRACTION.findall(q))
    decimals = set(_DECIMAL.findall(q))
    device = bool(re.search("手机|学习机|设备|同时播放|切换|平板", q))
    # 若问题限定了某项政策，不能拿同名商品的普通介绍当作相关证明。
    intents = [key for key in ("退款", "发票", "保修", "邮寄", "折扣", "优惠券", "答疑") if key in q]
    required = _required_fields(q)
    # 只匹配“数学、课程”等泛词不足以支持回答一条具体问题。
    generic = set(_terms(" ".join(subjects))) | {"课程", "学习", "内容", "教材", "老师", "购买", "商品", "学堂"}
    # 有明确学科但库中完全没有该学科，不能仅凭机构名相同就返回其他课程的介绍。
    if subjects:
        known = not subjects.isdisjoint(index.subjects) if index else any(
            subject in doc for subject in subjects for doc in docs)
        if not known:
            if method == "hybrid":
                record("fusion", started, 0)
            return []
    meaningful = {t for t in terms if len(t) >= 2 and t not in generic}
    result = []
    for idx in candidates:
        text = docs[idx]
        if codes and codes.isdisjoint(_CODE.findall(text)):
            continue
        # 多学科对比需要多份证据，不能要求每科说明都包含另一门课的权益。
        if any(key not in text for key in intents if not (key == "答疑" and len(subjects) > 1)):
            continue
        if any(not re.search(field, text) for field in required):
            continue
        if _PRICE.search(q) and not _PRICE.search(text):
            continue
        if fractions and fractions.isdisjoint(_FRACTION.findall(text)):
            continue
        if decimals and decimals.isdisjoint(_DECIMAL.findall(text)):
            continue
        d_subjects, d_plans = set(_COURSE.findall(text)), set(_PLAN.findall(text))
        if subjects and d_subjects and subjects.isdisjoint(d_subjects):
            continue
        if plans and d_plans and plans.isdisjoint(d_plans):
            continue
        if plans and not d_plans and not device and not codes:
            continue
        if device and not re.search("设备|手机|学习机|平板|切换|同时播放", text):
            continue
        lexical = {t for t in terms if t in text and (len(t) >= 2 or t.isdigit())}
        overlap = len(lexical) / max(1, sum(len(t) >= 2 or t.isdigit() for t in terms))
        semantic_match = bool(semantic and vec and vec.get(idx, 0.0) >= 0.65)
        if not semantic_match and (not lexical or (meaningful and not lexical - generic)):
            continue
        if method == "hybrid":
            # 互惠排名融合。名次从 1 开始，对没有入选该路的候选贡献 0 分。
            rrf = sum(1 / (60 + r[idx]) for r in ranks if idx in r)
            score = rrf * 61 / len(ranks)
            # 轻量特征重排，突出同一商品和课节；跨设备、组合问题允许多段证据。
            score += 0.6 * overlap
            if plans and d_plans and not device:
                score += 0.35 if len(d_plans) == 1 else 0.05
            if device and re.search("设备|学习机|手机|切换|平板", text):
                score += 0.5
            if fractions:
                score += 0.4 * len(fractions.intersection(_FRACTION.findall(text)))
        else:
            score = (bm if method == "bm25" else vec)[idx]
        result.append(dict(chunks[idx], score=round(score, 6)))
    result.sort(key=lambda c: c["score"], reverse=True)
    if method == "hybrid":
        # 融合包括两路去重、业务过滤和 RRF 排序。此时尚未精排、回取父块或截断到 Top-K。
        record("fusion", started, len(result))
    # 召回深度仍由原始 Top-K 决定。父块去重和重排需要在最终截断前拿到更多候选。
    return result[:top_k if take is None else max(0, take)]
