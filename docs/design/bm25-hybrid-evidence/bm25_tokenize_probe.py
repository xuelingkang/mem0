#!/usr/bin/env python3
"""BM25 稀疏编码的分词实测（fastembed `Qdrant/bm25` 原实现）。

打印每段样例走完 `remove_non_alphanumeric` → `SimpleTokenizer` → 英文词干这条链之后的
token 序列、落到稀疏向量里的非零项数，以及「按该序列，某条查询能否命中」的判定。

模型：`Qdrant/bm25` 的权重为空，真正决定分词的只有代码路径；仓库里的停用词表来自 HuggingFace
的模型快照。离线环境取不到该快照时，脚本用一个只含空 `config.json` 的本地目录当模型目录
（`specific_model_path`），停用词表为空——此时只影响英文常见词是否被过滤，分词与词干逻辑
仍走 fastembed 原实现，输出里 `stopwords` 字段会写明实际条数。

用法：
    python bm25_tokenize_probe.py
"""

import json
import os
import tempfile

from fastembed import SparseTextEmbedding
from fastembed.common.utils import remove_non_alphanumeric
from fastembed.sparse.utils.tokenizer import SimpleTokenizer

SAMPLES = [
    ("zh_sentence", "助手于 2026-12-15 承认上一轮判断错误：它把 `.md` 旧缓存当成了「文档中心的另一套现行流程」。"),
    ("zh_spaced", "支付宝 预下单 接口 amt_pre_pay_id"),
    ("class_name", "QdrantBackfill 调用 SearchRequest.top_k 参数"),
    ("env_key", "MEM0_GRAPH_ENABLED 打开后 graph.endpoint 必须可达"),
    ("snake_case", "bm25_backfill.py 里 _has_bm25_slot 决定是否写稀疏向量"),
    ("long_hex", "commit 376a7d94760a1d3d2267480b813ffda34c481fea 是本次基线"),
    ("task_id", "任务卡 t_4ec095eb 与分支 mem0/t_4ec095eb-bm25"),
    ("camel_mixed", "Recall@5 与 MRR 在 d0001 上同时上升"),
    ("sha256_64", "镜像摘要 sha256:6f1c2a9b4d8e7f30a5c6b1d2e3f405162738495a6b7c8d9e0f1a2b3c4d5e6f70 与上传清单一致"),
]

QUERIES = [
    ("zh_query_exact_run", "文档中心的另一套现行流程"),
    ("zh_query_partial", "文档中心的流程"),
    ("env_key_query", "MEM0_GRAPH_ENABLED"),
    ("class_query", "SearchRequest"),
    ("long_id_query", "376a7d94760a1d3d2267480b813ffda34c481fea"),
    ("sha256_query", "6f1c2a9b4d8e7f30a5c6b1d2e3f405162738495a6b7c8d9e0f1a2b3c4d5e6f70"),
]


def load_encoder(cache_dir=None):
    """装配编码器：离线时用只含空 config.json 的本地模型目录。"""
    model_dir = tempfile.mkdtemp(prefix="bm25_model_")
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        handle.write("{}")
    return SparseTextEmbedding(model_name="Qdrant/bm25", specific_model_path=model_dir, cache_dir=cache_dir)


def tokens_of(encoder, text):
    """返回 (tokens, stems)：前者是切分后的原始 token，后者是过滤与词干之后的入表词。"""
    cleaned = remove_non_alphanumeric(text)
    tokens = SimpleTokenizer.tokenize(cleaned)
    stems = encoder.model._stem(tokens)
    return tokens, stems


def main():
    encoder = load_encoder()
    print(
        json.dumps(
            {
                "probe": "encoder",
                "model": "Qdrant/bm25",
                "fastembed_class": type(encoder.model).__name__,
                "stopwords": len(encoder.model.stopwords),
                "token_max_length": encoder.model.token_max_length,
                "stemmer": type(encoder.model.stemmer).__name__ if encoder.model.stemmer else None,
            },
            ensure_ascii=False,
        )
    )

    doc_stems = {}
    for name, text in SAMPLES:
        tokens, stems = tokens_of(encoder, text)
        embedding = list(encoder.embed([text]))[0]
        doc_stems[name] = set(stems)
        print(
            json.dumps(
                {
                    "probe": "document",
                    "sample": name,
                    "text": text,
                    "tokens": tokens,
                    "stems": stems,
                    "nnz": len(embedding.indices),
                },
                ensure_ascii=False,
            )
        )

    for name, text in QUERIES:
        tokens, stems = tokens_of(encoder, text)
        query = list(encoder.query_embed([text]))[0]
        hits = {sample: sorted(set(stems) & stems_set) for sample, stems_set in doc_stems.items()}
        print(
            json.dumps(
                {
                    "probe": "query",
                    "sample": name,
                    "text": text,
                    "tokens": tokens,
                    "stems": stems,
                    "query_nnz": len(query.indices),
                    "matched_samples": {k: v for k, v in hits.items() if v},
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
