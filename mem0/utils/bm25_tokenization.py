"""BM25 稀疏编码的文本预处理：中文分词与技术标识符保留。

`Qdrant/bm25` 的 fastembed 编码链只按 `\\w+` 切词，连续汉字会被当成一个词，
查询里的局部中文短语因此拿不到词面交集。本模块在编码前把连续汉字串交给 jieba
切分并滤掉中文停用词与单字；ASCII 片段（配置项名、类名、提交号、任务编号等）
原样保留，交给 fastembed 原有的切词与词干处理。

写入、更新、查询与存量回填都调用同一个 `prepare_bm25_text`，共用
`BM25_ENCODING_VERSION`；点上的 `bm25_encoding` 字段记录编码版本，查询只认同版本
的点，两套分词写出的稀疏向量不会在同一集合里混用打分。
"""

from __future__ import annotations

import hashlib
import logging
import re

logger = logging.getLogger(__name__)

# 编码规则版本：写入时落在点的 payload 上，查询侧按它过滤；改分词规则必须递增。
BM25_ENCODING_VERSION = 2
BM25_ENCODING_FIELD = "bm25_encoding"
# 生成该点 `bm25` 稀疏向量时所用文本的 md5，用于识别正文已变而稀疏向量未重算的点。
BM25_SOURCE_HASH_FIELD = "bm25_source_hash"

# 只切连续汉字（含扩展 A 与兼容区）；日文假名、韩文、拉丁字母与符号都不进分词器。
_HAN_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

# 中文虚词与疑问词：不作为 BM25 词项。这类词在问句与大量文档里都会出现，
# 留着会让关键词一路给不相关文档加分；单个汉字同理（的/了/要/等/着）。
_ZH_STOPWORDS = frozenset(
    {
        "什么", "怎么", "怎样", "为什么", "怎么办", "如何", "多少", "多久", "哪个", "哪些", "哪里",
        "这个", "那个", "这些", "那些", "我们", "你们", "他们", "大家", "自己",
        "可以", "需要", "应该", "已经", "因为", "所以", "但是", "然后", "还是", "或者",
        "如果", "就是", "不是", "没有", "以及", "并且", "而且", "一个", "一些", "一遍",
        "一下", "以后", "之后", "之前", "时候", "期间", "现在", "目前", "同时", "有的",
        "不会", "不能", "不要", "还有", "还要", "不到", "一次", "这样", "那样", "负责",
    }
)


def tokenizer_available() -> bool:
    """检查 jieba 是否可导入；缺失时 BM25 路径整体退回纯向量。"""
    try:
        import jieba  # noqa: F401
    except ImportError:
        return False
    return True


def _load_jieba():
    """导入 jieba；缺失时抛出带安装提示的错误。"""
    try:
        import jieba
    except ImportError as exc:  # pragma: no cover - 入口已由 tokenizer_available 守卫
        raise RuntimeError("jieba is required for BM25 text preparation: pip install jieba") from exc
    return jieba


def _keep_token(token: str) -> bool:
    """过滤中文停用词与单个汉字；ASCII 词项一律保留。"""
    if token in _ZH_STOPWORDS:
        return False
    if len(token) == 1 and _HAN_RUN.fullmatch(token) is not None:
        return False
    return True


def prepare_bm25_text(text: str) -> str:
    """把文本里的连续汉字串切成词，滤掉中文停用词与单字，其余片段原样保留。

    返回以空格分隔的 token 序列：汉字词之间、汉字词与相邻 ASCII 片段之间都有空格，
    避免 `\\w+` 把「项」与紧随其后的标识符粘成一个 token。纯 ASCII 文本原样返回。
    """
    if not text:
        return text
    matches = list(_HAN_RUN.finditer(text))
    if not matches:
        return text

    jieba = _load_jieba()
    pieces: list[str] = []
    cursor = 0
    for match in matches:
        if match.start() > cursor:
            pieces.append(text[cursor:match.start()])
        pieces.extend(token for token in jieba.lcut(match.group(0)) if token.strip() and _keep_token(token))
        cursor = match.end()
    if cursor < len(text):
        pieces.append(text[cursor:])
    return " ".join(piece.strip() for piece in pieces if piece.strip())


def source_hash(text: str) -> str:
    """编码文本的 md5：写入与回填都记在 `BM25_SOURCE_HASH_FIELD` 上，供一致性核对。"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()
