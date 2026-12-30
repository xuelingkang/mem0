#!/usr/bin/env python3
"""三种编码模式在同一标注集上的检索对比（走 `Memory.search`，即 `/search` 调用的同一入口）。

三份同源集合共用同一批稠密向量与 payload：

  * `vector_only`：点只有稠密向量（存量形态，编码器不可用）；
  * `bm25_v1`：回填用旧规则（不切分中文，编码版本 1）写出 `bm25` 稀疏向量；
  * `bm25_v2`：回填用当前规则（jieba 切分中文，编码版本 2）写出 `bm25` 稀疏向量。

`bm25_v1` 由把 `bm25_tokenization.prepare_bm25_text` 换回恒等函数、版本号设为 1 得到，
与切分前的编码行为一致；查询侧在同一 profile 下运行，`keyword_search` 的版本过滤条件
随之指向对应版本。每条查询同时记录 `Memory.search` 的名次与耗时、直接调用
`keyword_search` 的关键词一路名次（证明纯中文关键词独立命中），按类别汇总
Recall@5 / MRR / 耗时与排序变化；随后在 v2 上跑四项回归：租户隔离、时间过滤、
降级、图谱联动，以及新增/更新写入路径的编码一致性。

用法：
    python bm25_eval_probe.py --env-file <仓库>/server/.env
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# 这两条要在导入 mem0 之前定下来：遥测事件在检索路径上，离线环境每发一次都要等超时。
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
for entry in (str(_REPO_ROOT), str(_HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import bm25_hybrid_corpus as corpus  # noqa: E402
from bm25_backfill_probe import as_uuid, make_encoder  # noqa: E402

from mem0.configs.base import MemoryConfig  # noqa: E402
from mem0.configs.embeddings.base import BaseEmbedderConfig  # noqa: E402
from mem0.embeddings.openai import OpenAIEmbedding  # noqa: E402
from mem0.memory import main as memory_main  # noqa: E402
from mem0.memory.main import Memory  # noqa: E402
from mem0.utils import bm25_tokenization as bm25_text  # noqa: E402
from mem0.utils.lemmatization import lemmatize_for_bm25  # noqa: E402

DIMS = 2048
TOP_K = 5
LATENCY_REPEATS = 3

_backfill_spec = importlib.util.spec_from_file_location("backfill_bm25", _REPO_ROOT / "server" / "backfill_bm25.py")
backfill_module = importlib.util.module_from_spec(_backfill_spec)
sys.modules["backfill_bm25"] = backfill_module
_backfill_spec.loader.exec_module(backfill_module)
backfill_bm25 = backfill_module.backfill_bm25
scan_coverage = backfill_module.scan_coverage


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_env(path):
    values = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


@contextlib.contextmanager
def encoding_profile(version, prepare):
    """临时切换编码规则（版本号 + 文本预处理），模拟旧版编码与当前编码。"""
    saved = (bm25_text.BM25_ENCODING_VERSION, bm25_text.prepare_bm25_text)
    bm25_text.BM25_ENCODING_VERSION = version
    bm25_text.prepare_bm25_text = prepare
    try:
        yield
    finally:
        bm25_text.BM25_ENCODING_VERSION, bm25_text.prepare_bm25_text = saved


def identity_prepare(text):
    """旧编码规则：不做中文切分，原样交给 fastembed。"""
    return text


def build_memory(path, env, *, collection="memories", graph_enabled=False):
    """按服务端配置形状建一个 `Memory` 实例（本地 Qdrant 目录 + 真实嵌入服务）。"""
    config = {
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": path, "collection_name": collection, "embedding_model_dims": DIMS},
        },
        "llm": {
            "provider": "openai",
            "config": {
                "api_key": env.get("LLM_API_KEY", "unused"),
                "openai_base_url": env.get("LLM_BASE_URL", "http://127.0.0.1:1/v1"),
                "model": env.get("MEM0_DEFAULT_LLM_MODEL", "unused"),
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "api_key": env.get("EMBEDDER_API_KEY", "ollama"),
                "openai_base_url": env.get("EMBEDDER_BASE_URL", "http://192.168.104.2:11434/v1"),
                "model": env.get("MEM0_DEFAULT_EMBEDDER_MODEL", "qwen3-embedding:4b"),
                "embedding_dims": DIMS,
            },
        },
        "history_db_path": os.path.join(path, "history.db"),
    }
    if graph_enabled:
        config["graph"] = {"enabled": True, "endpoint": "http://graph-bridge.invalid:8000", "weight": 0.5}
    memory = Memory(MemoryConfig(**config))
    memory.vector_store._bm25_encoder = False  # 哨兵：编码器不可用，写入不落稀疏向量
    return memory


def seed(memory, embedder):
    """按存量形态写入语料：稠密向量有、`bm25` 稀疏向量没有。"""
    texts = [doc["data"] for doc in corpus.CORPUS]
    vectors = embedder.embed_batch(texts, "add")
    payloads = [corpus.payload_for(doc) for doc in corpus.CORPUS]
    ids = [as_uuid(doc["key"]) for doc in corpus.CORPUS]
    memory.vector_store.insert(vectors, payloads, ids)
    return {as_uuid(doc["key"]): doc["key"] for doc in corpus.CORPUS}


def search_ids(memory, query, *, filters, top_k=TOP_K, **kwargs):
    """跑一次检索，返回结果 id 列表与 explain 里的打分明细。"""
    started = time.perf_counter()
    response = memory.search(query, top_k=top_k, filters=filters, explain=True, **kwargs)
    elapsed = (time.perf_counter() - started) * 1000
    results = response["results"]
    return [item["id"] for item in results], results, elapsed


def keyword_rank(memory, query, target_id, *, filters, top_k=TOP_K):
    """直接调 `keyword_search`：关键词一路自己的名次（不含语义分）。"""
    hits = memory.vector_store.keyword_search(lemmatize_for_bm25(query), top_k=top_k, filters=filters)
    if hits is None:
        return None, 0
    ids = [str(hit.id) for hit in hits]
    rank = ids.index(target_id) + 1 if target_id in ids else None
    return rank, len(ids)


def evaluate(memory, id_to_key, queries, *, filters, with_keyword_channel=False):
    """逐条查询取 top_k、算命中与耗时；每条查询重复多次取中位数耗时。"""
    rows = []
    for spec in queries:
        ids, results, elapsed = search_ids(memory, spec["query"], filters=filters)
        timings = [elapsed]
        for _ in range(LATENCY_REPEATS - 1):
            timings.append(search_ids(memory, spec["query"], filters=filters)[2])
        target_id = as_uuid(spec["target"])
        rank = ids.index(target_id) + 1 if target_id in ids else None
        top = results[0] if results else {}
        kw_rank, kw_hits = (
            keyword_rank(memory, spec["query"], target_id, filters=filters)
            if with_keyword_channel
            else (None, 0)
        )
        rows.append(
            {
                "key": spec["key"],
                "category": spec["category"],
                "target": spec["target"],
                "rank": rank,
                "hit5": rank is not None,
                "rr": (1.0 / rank) if rank else 0.0,
                "top1": id_to_key.get(ids[0]) if ids else None,
                "latency_ms": round(statistics.median(timings), 2),
                "bm25_score_top": round((top.get("score_details") or {}).get("bm25_score", 0.0), 4),
                "max_possible": round((top.get("score_details") or {}).get("max_possible_score", 0.0), 2),
                "keyword_rank": kw_rank,
                "keyword_hits": kw_hits,
            }
        )
    return rows


def summarise(rows):
    """按类别与整体汇总 Recall@5 / MRR / 耗时 / 关键词一路命中。"""

    def bucket(subset):
        if not subset:
            return {}
        return {
            "n": len(subset),
            "recall_at_5": round(sum(1 for r in subset if r["hit5"]) / len(subset), 3),
            "mrr": round(sum(r["rr"] for r in subset) / len(subset), 3),
            "latency_ms_median": round(statistics.median([r["latency_ms"] for r in subset]), 2),
            "bm25_signal_queries": sum(1 for r in subset if r["bm25_score_top"] > 0),
            "keyword_channel_top5": sum(1 for r in subset if r["keyword_rank"] is not None),
            "keyword_channel_rank1": sum(1 for r in subset if r["keyword_rank"] == 1),
        }

    categories = sorted({row["category"] for row in rows})
    return {
        "overall": bucket(rows),
        "by_category": {category: bucket([r for r in rows if r["category"] == category]) for category in categories},
    }


def rank_changes(rows_v, rows_new):
    """逐条比较两模式的名次变化：改善 / 变差 / 不变（未进 top_k 记作缺失）。"""
    improved, degraded, same = [], [], 0
    for old, new in zip(rows_v, rows_new):
        old_rank = old["rank"] if old["rank"] is not None else TOP_K + 1
        new_rank = new["rank"] if new["rank"] is not None else TOP_K + 1
        if new_rank < old_rank:
            improved.append({"key": old["key"], "from": old["rank"], "to": new["rank"]})
        elif new_rank > old_rank:
            degraded.append({"key": old["key"], "from": old["rank"], "to": new["rank"]})
        else:
            same += 1
    return {"improved": improved, "degraded": degraded, "unchanged": same}


def store_micro_latency(memory, query, filters, repeats=5):
    """存储侧耗时：稠密检索与关键词检索各取中位数（不含嵌入与打分）。"""
    vector = memory.embedding_model.embed(query, "search")
    lemmatized = lemmatize_for_bm25(query)
    dense_times, sparse_times = [], []
    for _ in range(repeats):
        started = time.perf_counter()
        memory.vector_store.search(query=query, vectors=vector, top_k=20, filters=filters)
        dense_times.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        memory.vector_store.keyword_search(query=lemmatized, top_k=20, filters=filters)
        sparse_times.append((time.perf_counter() - started) * 1000)
    return {
        "dense_ms_median": round(statistics.median(dense_times), 3),
        "keyword_ms_median": round(statistics.median(sparse_times), 3),
    }


def check_write_path(workdir, env, embedder, scope_a):
    """新增与更新路径用同一编码规则：写入即带版本与源文本摘要，中文局部查询能命中。"""
    path = os.path.join(workdir, "write_path")
    memory = build_memory(path, env)
    encoder = make_encoder()
    memory.vector_store._bm25_encoder = encoder
    text = "巡检补充：容器重启后要重新挂载数据卷，否则历史库读取会失败。"
    point_id = as_uuid("write_new_doc")
    memory.vector_store.insert(
        vectors=[embedder.embed(text, "add")],
        payloads=[{"data": text, "text_lemmatized": lemmatize_for_bm25(text), "user_id": corpus.TENANT_A}],
        ids=[point_id],
    )
    record = memory.vector_store.client.retrieve(
        collection_name=memory.vector_store.collection_name, ids=[point_id], with_payload=True, with_vectors=True
    )[0]
    inserted = {
        "encoding": record.payload.get(bm25_text.BM25_ENCODING_FIELD),
        "source_hash_ok": record.payload.get(bm25_text.BM25_SOURCE_HASH_FIELD) == bm25_text.source_hash(text),
        "has_bm25": bool(list(record.vector.get("bm25").indices)),
    }
    rank_before, _ = keyword_rank(memory, "重新挂载数据卷", point_id, filters=scope_a)

    new_text = "巡检补充：容器重启后要重新挂载证书卷，否则握手会失败。"
    memory.vector_store.update(
        vector_id=point_id,
        vector=embedder.embed(new_text, "add"),
        payload={"data": new_text, "text_lemmatized": lemmatize_for_bm25(new_text), "user_id": corpus.TENANT_A},
    )
    record = memory.vector_store.client.retrieve(
        collection_name=memory.vector_store.collection_name, ids=[point_id], with_payload=True, with_vectors=True
    )[0]
    updated = {
        "encoding": record.payload.get(bm25_text.BM25_ENCODING_FIELD),
        "source_hash_ok": record.payload.get(bm25_text.BM25_SOURCE_HASH_FIELD) == bm25_text.source_hash(new_text),
        "text_updated": record.payload.get("data") == new_text,
    }
    old_rank, _ = keyword_rank(memory, "重新挂载数据卷", point_id, filters=scope_a)
    new_rank, _ = keyword_rank(memory, "重新挂载证书卷", point_id, filters=scope_a)
    return {
        "probe": "write_path",
        "inserted": inserted,
        "keyword_rank_after_insert": rank_before,
        "updated": updated,
        "keyword_rank_old_text_after_update": old_rank,
        "keyword_rank_new_text_after_update": new_rank,
    }


def check_version_isolation(hybrid_v1):
    """版本混用守卫：查询按当前版本过滤，旧版本（v1）写出的点不会被关键词一路命中。"""
    scope_a = {"user_id": corpus.TENANT_A}
    hits = hybrid_v1.vector_store.keyword_search(lemmatize_for_bm25("重新挂载数据卷"), top_k=5, filters=scope_a)
    return {
        "probe": "version_isolation",
        "query_version": bm25_text.BM25_ENCODING_VERSION,
        "legacy_collection_coverage": scan_coverage(hybrid_v1.vector_store.client, "memories"),
        "legacy_keyword_hits": None if hits is None else [str(hit.id) for hit in hits],
    }


def check_tenant_isolation(hybrid, id_to_key, scope_a, scope_b):
    """租户隔离：两个租户共用标识符，混合检索不得把另一租户的点带进结果或加分。"""
    ids_a, results_a, _ = search_ids(hybrid, "MEM0_DECAY_ENABLED 控制什么", filters=scope_a, top_k=10)
    ids_b, _, _ = search_ids(hybrid, "MEM0_DECAY_ENABLED 控制什么", filters=scope_b, top_k=10)
    b_ids = {as_uuid(doc["key"]) for doc in corpus.CORPUS if doc.get("user_id") == corpus.TENANT_B}
    a_ids = {as_uuid(doc["key"]) for doc in corpus.CORPUS if doc.get("user_id", corpus.TENANT_A) == corpus.TENANT_A}
    scored_a = [
        {
            "key": id_to_key.get(item["id"]),
            "bm25_score": round((item.get("score_details") or {}).get("bm25_score", 0.0), 4),
        }
        for item in results_a
    ]
    bm25_keys = [entry["key"] for entry in scored_a if entry["bm25_score"] > 0]
    return {
        "probe": "tenant_isolation",
        "tenant_a_top": [id_to_key.get(i) for i in ids_a],
        "tenant_a_scored": scored_a,
        "tenant_b_top": [id_to_key.get(i) for i in ids_b],
        "a_leaks_b": bool(set(ids_a) & b_ids),
        "b_leaks_a": bool(set(ids_b) & a_ids),
        "a_ids_in_tenant_a": set(ids_a) <= a_ids,
        "b_ids_in_tenant_b": set(ids_b) <= b_ids,
        "bm25_scored_keys_tenant_a": bm25_keys,
        "bm25_scored_keys_all_tenant_a": set(bm25_keys)
        <= {doc["key"] for doc in corpus.CORPUS if doc.get("user_id", corpus.TENANT_A) == corpus.TENANT_A},
    }


def check_time_filter(vector_only, hybrid, scope_a):
    """时间过滤：同一标识符的旧结论已失效，as_of 与默认读都要在两种模式下一致。"""
    out = {"probe": "time_filter"}
    cases = [
        ("default_read", {}),
        ("as_of_before_invalidation", {"as_of": "2026-02-01"}),
        ("as_of_after_invalidation", {"as_of": "2026-04-01"}),
        ("include_invalidated", {"include_invalidated": True}),
    ]
    for name, kwargs in cases:
        ids_v, _, _ = search_ids(vector_only, "MEM0_DECAY_ENABLED 的结论", filters=scope_a, top_k=10, **kwargs)
        ids_h, _, _ = search_ids(hybrid, "MEM0_DECAY_ENABLED 的结论", filters=scope_a, top_k=10, **kwargs)
        out[name] = {
            "vector_only": {"time_old": as_uuid("time_old") in ids_v, "time_new": as_uuid("time_new") in ids_v},
            "hybrid": {"time_old": as_uuid("time_old") in ids_h, "time_new": as_uuid("time_new") in ids_h},
        }
    return out


def check_degradation(vector_only, hybrid, id_to_key, scope_a, workdir, env, embedder):
    """降级：编码器不可用、集合没有稀疏槽位、稀疏查询报错、jieba 缺失，都不影响语义检索。"""
    query = "MEM0_DECAY_ENABLED 控制什么"
    baseline_ids, _, _ = search_ids(vector_only, query, filters=scope_a, top_k=10)

    # (a) 编码器不可用（哨兵态）：结果与纯向量基线逐条相同
    hybrid_encoder = hybrid.vector_store._bm25_encoder
    hybrid.vector_store._bm25_encoder = False
    ids_no_encoder, results_no_encoder, _ = search_ids(hybrid, query, filters=scope_a, top_k=10)
    bm25_scores = [round((item.get("score_details") or {}).get("bm25_score", 0.0), 4) for item in results_no_encoder]
    max_possible = (results_no_encoder[0].get("score_details") or {}).get("max_possible_score")
    hybrid.vector_store._bm25_encoder = hybrid_encoder

    # (b) 集合没有 bm25 槽位（早于混合检索建的库）
    path = os.path.join(workdir, "no_slot")
    client = QdrantClient(path=path)
    client.create_collection(
        collection_name="memories", vectors_config=VectorParams(size=DIMS, distance=Distance.COSINE)
    )
    client.close()
    no_slot = build_memory(path, env)
    seed(no_slot, embedder)
    ids_no_slot, results_no_slot, _ = search_ids(no_slot, query, filters=scope_a, top_k=10)
    slot_flag = no_slot.vector_store._has_bm25_slot

    # (c) 稀疏查询抛错：keyword_search 内部吞掉异常，检索照常返回
    original_query_points = hybrid.vector_store.client.query_points

    def failing_sparse_query(*args, **kwargs):
        if kwargs.get("using") == "bm25":
            raise RuntimeError("sparse query failed")
        return original_query_points(*args, **kwargs)

    hybrid.vector_store.client.query_points = failing_sparse_query
    ids_sparse_error, results_sparse_error, _ = search_ids(hybrid, query, filters=scope_a, top_k=10)
    hybrid.vector_store.client.query_points = original_query_points

    # (d) jieba 缺失：编码器装配拒绝启用，检索与纯向量逐条相同
    original_available = bm25_text.tokenizer_available
    bm25_text.tokenizer_available = lambda: False
    hybrid.vector_store._bm25_encoder = None
    try:
        ids_no_jieba, results_no_jieba, _ = search_ids(hybrid, query, filters=scope_a, top_k=10)
        keyword_after = hybrid.vector_store.keyword_search("重新挂载数据卷", top_k=5, filters=scope_a)
    finally:
        bm25_text.tokenizer_available = original_available
        hybrid.vector_store._bm25_encoder = hybrid_encoder

    return {
        "probe": "degradation",
        "encoder_unavailable": {
            "same_ids_as_vector_only": ids_no_encoder == baseline_ids,
            "bm25_scores": bm25_scores,
            "max_possible_score": max_possible,
            "results": len(ids_no_encoder),
        },
        "no_sparse_slot": {
            "has_bm25_slot": slot_flag,
            "same_ids_as_vector_only": ids_no_slot == baseline_ids,
            "results": len(ids_no_slot),
        },
        "sparse_query_error": {
            "same_ids_as_vector_only": ids_sparse_error == baseline_ids,
            "results": len(results_sparse_error),
        },
        "jieba_unavailable": {
            "same_ids_as_vector_only": ids_no_jieba == baseline_ids,
            "keyword_search_returns_none": keyword_after is None,
            "results": len(ids_no_jieba),
        },
    }


def check_graph_linkage(workdir, env, embedder, id_to_key, scope_a):
    """图谱联动：图信号与 BM25 并存时，图状态与图加分不受 BM25 影响。"""
    query = "配置项 MEM0_DECAY_ENABLED 控制什么"
    path = os.path.join(workdir, "graph")
    memory = build_memory(path, env, graph_enabled=True)
    seed(memory, embedder)
    encoder = make_encoder()
    memory.vector_store._bm25_encoder = encoder
    backfill_bm25(memory.vector_store.client, memory.vector_store.collection_name, encoder, batch_size=16)

    target_id = as_uuid("cfg_decay")
    facts = [{"episodes": [target_id], "invalid_at": None}]
    original = memory_main.search_graph_facts_with_status
    memory_main.search_graph_facts_with_status = lambda *args, **kwargs: (facts, "ok")
    try:
        memory.vector_store._bm25_encoder = False
        vector_ids, vector_results, _ = search_ids(memory, query, filters=scope_a, top_k=5)
        memory.vector_store._bm25_encoder = encoder
        hybrid_ids, hybrid_results, _ = search_ids(memory, query, filters=scope_a, top_k=5)
    finally:
        memory_main.search_graph_facts_with_status = original

    def detail(results, key):
        for item in results:
            if item["id"] == as_uuid(key):
                details = item.get("score_details") or {}
                return {
                    "graph_boost": details.get("graph_boost"),
                    "graph_facts": details.get("graph_facts"),
                    "bm25_score": details.get("bm25_score"),
                    "max_possible_score": details.get("max_possible_score"),
                    "graph_status": item.get("graph_status"),
                }
        return None

    return {
        "probe": "graph_linkage",
        "target": "cfg_decay",
        "vector_only": detail(vector_results, "cfg_decay"),
        "hybrid": detail(hybrid_results, "cfg_decay"),
        "status_all_ok": all(item.get("graph_status") == "ok" for item in hybrid_results),
        "target_in_top5_both": as_uuid("cfg_decay") in vector_ids and as_uuid("cfg_decay") in hybrid_ids,
    }


def main():
    parser = argparse.ArgumentParser(description="纯向量、旧 BM25 与新 BM25 的检索对比实测")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / "server" / ".env"))
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    env = load_env(args.env_file) if os.path.exists(args.env_file) else {}
    workdir = args.workdir or tempfile.mkdtemp(prefix="bm25_eval_probe_")
    embedder = OpenAIEmbedding(
        BaseEmbedderConfig(
            model=env.get("MEM0_DEFAULT_EMBEDDER_MODEL", "qwen3-embedding:4b"),
            api_key=env.get("EMBEDDER_API_KEY", "ollama"),
            openai_base_url=env.get("EMBEDDER_BASE_URL", "http://192.168.104.2:11434/v1"),
            embedding_dims=DIMS,
        )
    )
    scope_a = {"user_id": corpus.TENANT_A}
    scope_b = {"user_id": corpus.TENANT_B}
    emit(
        {
            "probe": "setup",
            "workdir": workdir,
            "docs": len(corpus.CORPUS),
            "docs_tenant_a": sum(1 for d in corpus.CORPUS if d.get("user_id", corpus.TENANT_A) == corpus.TENANT_A),
            "queries": len(corpus.QUERIES),
            "categories": sorted({q["category"] for q in corpus.QUERIES}),
            "encoding_version": bm25_text.BM25_ENCODING_VERSION,
            "top_k": TOP_K,
            "latency_repeats": LATENCY_REPEATS,
        }
    )

    vector_only = build_memory(os.path.join(workdir, "vector_only"), env)
    id_to_key = seed(vector_only, embedder)
    emit(
        {
            "probe": "fixture",
            "collection": "vector_only",
            "coverage": scan_coverage(vector_only.vector_store.client, "memories"),
        }
    )

    hybrid_v1 = build_memory(os.path.join(workdir, "hybrid_v1"), env)
    seed(hybrid_v1, embedder)
    with encoding_profile(1, identity_prepare):
        encoder = make_encoder()
        hybrid_v1.vector_store._bm25_encoder = encoder
        backfill_v1 = backfill_bm25(hybrid_v1.vector_store.client, "memories", encoder, batch_size=16)
    emit(
        {
            "probe": "fixture",
            "collection": "hybrid_v1",
            "backfill": backfill_v1,
            "coverage": scan_coverage(hybrid_v1.vector_store.client, "memories"),
        }
    )

    hybrid_v2 = build_memory(os.path.join(workdir, "hybrid_v2"), env)
    seed(hybrid_v2, embedder)
    encoder = make_encoder()
    hybrid_v2.vector_store._bm25_encoder = encoder
    backfill_v2 = backfill_bm25(hybrid_v2.vector_store.client, "memories", encoder, batch_size=16)
    emit(
        {
            "probe": "fixture",
            "collection": "hybrid_v2",
            "backfill": backfill_v2,
            "coverage": scan_coverage(hybrid_v2.vector_store.client, "memories"),
        }
    )

    vector_rows = evaluate(vector_only, id_to_key, corpus.QUERIES, filters=scope_a)
    with encoding_profile(1, identity_prepare):
        v1_rows = evaluate(
            hybrid_v1, id_to_key, corpus.QUERIES, filters=scope_a, with_keyword_channel=True
        )
    v2_rows = evaluate(hybrid_v2, id_to_key, corpus.QUERIES, filters=scope_a, with_keyword_channel=True)

    emit({"probe": "summary", "mode": "vector_only", **summarise(vector_rows)})
    emit({"probe": "summary", "mode": "bm25_v1", **summarise(v1_rows)})
    emit({"probe": "summary", "mode": "bm25_v2", **summarise(v2_rows)})
    emit(
        {
            "probe": "rank_changes",
            "v2_vs_vector_only": rank_changes(vector_rows, v2_rows),
            "v2_vs_v1": rank_changes(v1_rows, v2_rows),
            "v1_vs_vector_only": rank_changes(vector_rows, v1_rows),
        }
    )
    emit(
        {
            "probe": "per_query",
            "rows": [
                {
                    "key": v["key"],
                    "category": v["category"],
                    "target": v["target"],
                    "vector_rank": v["rank"],
                    "v1_rank": o["rank"],
                    "v2_rank": n["rank"],
                    "vector_top1": v["top1"],
                    "v1_top1": o["top1"],
                    "v2_top1": n["top1"],
                    "vector_latency_ms": v["latency_ms"],
                    "v1_latency_ms": o["latency_ms"],
                    "v2_latency_ms": n["latency_ms"],
                    "v1_bm25_score_top": o["bm25_score_top"],
                    "v2_bm25_score_top": n["bm25_score_top"],
                    "v1_keyword_rank": o["keyword_rank"],
                    "v2_keyword_rank": n["keyword_rank"],
                    "v2_max_possible": n["max_possible"],
                }
                for v, o, n in zip(vector_rows, v1_rows, v2_rows)
            ],
        }
    )
    emit(
        {
            "probe": "store_micro_latency",
            "query": "MEM0_DECAY_ENABLED 控制什么",
            "vector_only": store_micro_latency(vector_only, "MEM0_DECAY_ENABLED 控制什么", scope_a),
            "hybrid_v2": store_micro_latency(hybrid_v2, "MEM0_DECAY_ENABLED 控制什么", scope_a),
        }
    )

    emit(check_write_path(workdir, env, embedder, scope_a))
    emit(check_version_isolation(hybrid_v1))
    emit(check_tenant_isolation(hybrid_v2, id_to_key, scope_a, scope_b))
    emit(check_time_filter(vector_only, hybrid_v2, scope_a))
    emit(check_degradation(vector_only, hybrid_v2, id_to_key, scope_a, workdir, env, embedder))
    emit(check_graph_linkage(workdir, env, embedder, id_to_key, scope_a))
    emit({"probe": "done"})


if __name__ == "__main__":
    main()
