#!/usr/bin/env python3
"""复现 `q_sem_backfill`、`q_sem_schedule` 的逐候选融合读数。

对每条查询跑两遍：

* 真实路径 `Memory.search`（`/search` 调用的同一入口），取 `top_k=5` 结果与 `explain`；
* 按 `Memory._search_vector_store` 的步骤重放一遍：语义候选池（`max(top_k*4, 60)`）、
  关键词命中与原始分、sigmoid 归一化、实体加成、时间因子、`score_and_rank` 全量排序。

每个候选给出两路原始分、实际参与融合的值、ID、分词文本、阈值与截断结果、最终名次；
重放的 top_k 结果与真实路径逐项比对（id 列表与分数）。夹具与原 45 问基准同源：
`bm25_hybrid_corpus.CORPUS` 按当前编码规则（版本 2）回填，租户作用域 `eval_tenant_a`。

用法：
    python fusion_trace_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BASE_EVIDENCE = _HERE.parent / "bm25-hybrid-evidence"
_REPO_ROOT = _HERE.parent.parent.parent
for entry in (str(_REPO_ROOT), str(_BASE_EVIDENCE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import bm25_hybrid_corpus as corpus  # noqa: E402
from bm25_eval_probe import (  # noqa: E402
    DIMS,
    TOP_K,
    as_uuid,
    backfill_bm25,
    build_memory,
    load_env,
    make_encoder,
    seed,
)

from mem0.memory import main as memory_main  # noqa: E402
from mem0.utils import bm25_tokenization as bm25_text  # noqa: E402
from mem0.utils.entity_extraction import extract_entities  # noqa: E402
from mem0.utils.lemmatization import lemmatize_for_bm25  # noqa: E402
from mem0.utils.scoring import get_bm25_params, normalize_bm25, score_and_rank  # noqa: E402

TRACE_QUERIES = ("q_sem_backfill", "q_sem_schedule")


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


_HAN_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def jieba_segments(text):
    """连续汉字串交给 jieba 后的原始切分（过滤停用词与单字之前），用来说明词项来源。"""
    import jieba

    return [token for run in _HAN_RUN.findall(text) for token in jieba.lcut(run)]


def _round(value, digits=6):
    return None if value is None else round(float(value), digits)


def trace_query(memory, id_to_key, spec, filters, *, top_k=TOP_K, threshold=0.1):
    """重放一次 `_search_vector_store` 并把候选池逐项读数输出。"""
    query = spec["query"]
    target_id = as_uuid(spec["target"])

    # 真实路径：与 `POST /search` 同一个入口，explain 给出融合后的分项。
    real = memory.search(query, top_k=top_k, filters=filters, explain=True)["results"]
    real_ids = [item["id"] for item in real]
    real_scores = {item["id"]: item["score"] for item in real}

    query_lemmatized = lemmatize_for_bm25(query)
    query_bm25_text = bm25_text.prepare_bm25_text(query_lemmatized)
    query_terms = query_bm25_text.split()

    embeddings = memory.embedding_model.embed(query, "search")
    internal_limit = max(top_k * 4, 60)
    # 真实路径在 `search()` 里把双时态谓词与业务 filters 合并后传入。
    merged_filters = memory_main._with_bitemporal_filter(filters, None, False, False)
    semantic_results = memory.vector_store.search(
        query=query, vectors=embeddings, top_k=internal_limit, filters=merged_filters
    )
    # 同一嵌入下取全量候选：看清「租户 + 双时态过滤后的可见点」与候选预算截断各去掉多少。
    semantic_full = memory.vector_store.search(
        query=query, vectors=embeddings, top_k=len(corpus.CORPUS), filters=merged_filters
    )
    eligible_ids = [str(mem.id) for mem in semantic_full]
    pool_ids = {str(mem.id) for mem in semantic_results}
    outside_budget = [
        {"key": id_to_key.get(mem_id), "semantic_rank": position}
        for position, mem_id in enumerate(eligible_ids, 1)
        if mem_id not in pool_ids
    ]
    keyword_results = (
        memory.vector_store.keyword_search(query=query_lemmatized, top_k=internal_limit, filters=merged_filters) or []
    )

    midpoint, steepness = get_bm25_params(query, lemmatized=query_lemmatized)
    param_terms = len(query_lemmatized.split()) if query_lemmatized else 1

    keyword_rows = []
    bm25_scores = {}
    for position, hit in enumerate(keyword_results, 1):
        mem_id = str(hit.id)
        raw = float(hit.score)
        normalized = normalize_bm25(raw, midpoint, steepness)
        keyword_rows.append(
            {
                "keyword_rank": position,
                "id": mem_id,
                "key": id_to_key.get(mem_id),
                "raw": _round(raw),
                "normalized": _round(normalized),
            }
        )
        if raw > 0:
            bm25_scores[mem_id] = normalized

    candidates = []
    payload_by_id = {}
    semantic_rank = {}
    for position, mem in enumerate(semantic_results, 1):
        payload = mem.payload if hasattr(mem, "payload") else {}
        mem_id = str(mem.id)
        semantic_rank[mem_id] = position
        payload_by_id[mem_id] = payload
        if memory_main._payload_is_expired(payload):
            continue
        candidates.append({"id": mem_id, "score": mem.score, "payload": payload})

    query_entities = extract_entities(query)
    entity_boosts = memory._compute_entity_boosts(query_entities, filters) if query_entities else {}
    decay_factors = memory._decay_factors(candidates)
    graph_boosts, graph_facts, graph_status = memory_main._compute_graph_hits(memory, query, candidates, filters)

    full = score_and_rank(
        semantic_results=candidates,
        bm25_scores=bm25_scores,
        entity_boosts=entity_boosts,
        threshold=threshold,
        top_k=len(candidates),
        explain=True,
        decay_factors=decay_factors,
        graph_boosts=graph_boosts,
        graph_facts=graph_facts,
    )
    replay_top5 = [row["id"] for row in full[:top_k]]
    replay_matches_real = replay_top5 == real_ids and all(
        abs(row["score"] - real_scores[row["id"]]) < 1e-12 for row in full[:top_k]
    )

    docs = {as_uuid(doc["key"]): doc for doc in corpus.CORPUS}
    keyword_by_id = {row["id"]: row for row in keyword_rows}

    rows = []
    for rank, scored in enumerate(full, 1):
        mem_id = scored["id"]
        details = scored["score_details"]
        key = id_to_key.get(mem_id)
        doc = docs.get(mem_id, {})
        doc_text = doc.get("data", "")
        doc_bm25_text = bm25_text.prepare_bm25_text(doc.get("text_lemmatized") or doc_text)
        doc_terms = set(doc_bm25_text.lower().split())
        kw = keyword_by_id.get(mem_id)
        rows.append(
            {
                "final_rank": rank,
                "key": key,
                "id": mem_id,
                "target": mem_id == target_id,
                "semantic_score": _round(details["semantic_score"]),
                "semantic_rank": semantic_rank.get(mem_id),
                "bm25_raw": _round(kw["raw"]) if kw else 0.0,
                "keyword_rank": kw["keyword_rank"] if kw else None,
                "bm25_norm": _round(details["bm25_score"]),
                "entity_boost": _round(details["entity_boost"]),
                "graph_boost": details.get("graph_boost"),
                "decay_weight": details.get("decay_weight"),
                "raw_combined": _round(details["raw_score"]),
                "max_possible_score": _round(details["max_possible_score"]),
                "combined": _round(details["final_score"]),
                "in_top5": mem_id in replay_top5,
                "doc_bm25_text": doc_bm25_text,
                "overlap_tokens": sorted(doc_terms & set(query_terms)),
            }
        )

    dropped = []
    for position, mem in enumerate(semantic_results, 1):
        mem_id = str(mem.id)
        if any(candidate["id"] == mem_id for candidate in candidates):
            continue
        dropped.append({"key": id_to_key.get(mem_id), "id": mem_id, "semantic_rank": position})

    target_row = next((row for row in rows if row["id"] == target_id), None)
    target_doc = docs.get(target_id, {})
    candidate_ids = {candidate["id"] for candidate in candidates}
    outside_candidate_set = [
        {"key": id_to_key.get(mem_id), "semantic_rank": position}
        for position, mem_id in enumerate(eligible_ids, 1)
        if mem_id not in candidate_ids
    ]
    return {
        "probe": "query_trace",
        "key": spec["key"],
        "category": spec["category"],
        "query": query,
        "target": spec["target"],
        "target_id": target_id,
        "query_lemmatized": query_lemmatized,
        "query_bm25_text": query_bm25_text,
        "query_bm25_terms": query_terms,
        "query_jieba_raw": jieba_segments(query),
        "target_jieba_raw": jieba_segments(target_doc.get("text_lemmatized") or target_doc.get("data", "")),
        "target_data": target_doc.get("data"),
        "param_term_count": param_terms,
        "bm25_midpoint": midpoint,
        "bm25_steepness": steepness,
        "internal_limit": internal_limit,
        "eligible_pool_size": len(eligible_ids),
        "semantic_pool_size": len(semantic_results),
        "keyword_pool_size": len(keyword_results),
        "candidate_count": len(candidates),
        "scored_candidate_count": len(full),
        "threshold_dropped": len(candidates) - len(full),
        "outside_candidate_budget": outside_budget,
        "outside_candidate_set": outside_candidate_set,
        "expired_or_dropped": dropped,
        "threshold": threshold,
        "entity_boost_count": len(entity_boosts),
        "decay_enabled": decay_factors is not None,
        "graph_status": graph_status,
        "max_possible_score": rows[0]["max_possible_score"] if rows else None,
        "replay_matches_real": replay_matches_real,
        "real_top5": [
            {
                "key": id_to_key.get(item["id"]),
                "id": item["id"],
                "score": _round(item["score"]),
                **{
                    field: _round((item.get("score_details") or {}).get(field))
                    for field in ("semantic_score", "bm25_score", "raw_score", "max_possible_score")
                },
            }
            for item in real
        ],
        "target_row": target_row,
        "keyword_hits": keyword_rows[:10],
        "candidates": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="复现两条语义退化查询的逐候选融合读数")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / "server" / ".env"))
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    env = load_env(args.env_file) if os.path.exists(args.env_file) else {}
    workdir = args.workdir or tempfile.mkdtemp(prefix="fusion_trace_probe_")
    query_specs = {spec["key"]: spec for spec in corpus.QUERIES}
    queries = [query_specs[key] for key in TRACE_QUERIES]
    filters = {"user_id": corpus.TENANT_A}

    emit(
        {
            "probe": "setup",
            "workdir": workdir,
            "docs": len(corpus.CORPUS),
            "queries": list(TRACE_QUERIES),
            "encoding_version": bm25_text.BM25_ENCODING_VERSION,
            "top_k": TOP_K,
            "dims": DIMS,
        }
    )

    memory = build_memory(os.path.join(workdir, "hybrid_v2"), env)
    id_to_key = seed(memory, memory.embedding_model)
    encoder = make_encoder()
    memory.vector_store._bm25_encoder = encoder
    backfill = backfill_bm25(memory.vector_store.client, memory.vector_store.collection_name, encoder, batch_size=16)
    emit({"probe": "fixture", "backfill": backfill})

    for spec in queries:
        emit(trace_query(memory, id_to_key, spec, filters))
    emit({"probe": "done"})


if __name__ == "__main__":
    main()