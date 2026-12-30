#!/usr/bin/env python3
"""服务同构配置下四种融合策略的复核评测。

夹具按 `server/main.py` 的 `DEFAULT_CONFIG` 形状装配 `Memory`：检索衰减按 `MEM0_DECAY_ENABLED`、
图检索按 `MEM0_GRAPH_ENABLED` 及各自默认值进入配置（与主检出 `server/.env` 一致，值由 `--env-file`
读取），向量库用本地目录 Qdrant（服务端是 Qdrant 服务），LLM 段是占位（检索路径不调用 LLM）。

四条策略共用一次信号采集（同一查询嵌入、同一语义候选池、同一关键词预算、同一阈值）：

  * `vector_only`：纯向量，按 `semantic * decay_weight` 排序；
  * `equal_weight`：当前真实路径 `Memory.search` 的等权融合（直接调用 `score_and_rank`）；
  * `weighted`：加权融合 `(semantic + λ·bm25_norm + 实体 + 图) / (1 + λ + 实体满权 + 图满权)`，
    λ 在 tuning 主题上选定；
  * `rrf`：倒数排名融合 `1/(k + rank_sem) + w/(k + rank_kw)`（未进关键词一路只计语义项），
    k 与 w 在 tuning 主题上选定。

时间因子（decay_weight）对四条策略同构地作为融合完成后的乘法因子，与现有 `score_and_rank`
的 `final = combined * decay_weight` 一致。夹具把检索返回后的异步访问足迹写入换成本地记录器，
使 176 条查询在同一集合快照上评测（写入发生在结果返回之后，不参与本次打分）。

调用参数取服务默认：`top_k=20`、`threshold=0.1`，候选池 `internal_limit = max(top_k*4, 60) = 80`；
Recall@5 / MRR@5 取返回序列前 5 名。参数网格、选参规则与判据在代码里先行写定，holdout 主题
不参与选参。另用同一份信号做 `decay_off` / `decay_off_graph_off` 两种配置的复算，给出配置差异
对结论的影响。

用法：
    python fusion_reselection_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BASE_EVIDENCE = _HERE.parent / "bm25-hybrid-evidence"
_REPO_ROOT = _HERE.parent.parent.parent
for entry in (str(_REPO_ROOT), str(_HERE), str(_BASE_EVIDENCE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import fusion_reselection_corpus as corpus  # noqa: E402
import bm25_eval_probe as base_eval  # noqa: E402

from mem0.memory import main as memory_main  # noqa: E402
from mem0.utils import bm25_tokenization as bm25_text  # noqa: E402
from mem0.utils.entity_extraction import extract_entities  # noqa: E402
from mem0.utils.lemmatization import lemmatize_for_bm25  # noqa: E402
from mem0.utils.scoring import get_bm25_params, normalize_bm25, score_and_rank  # noqa: E402

# 服务默认的检索参数（`Memory.search` 的签名默认值）与由此得到的候选池大小。
RETURN_TOP_K = 20
THRESHOLD = 0.1
INTERNAL_LIMIT = max(RETURN_TOP_K * 4, 60)
LATENCY_REPEATS = 3
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 20261230

# 预先固定的参数网格与判据（不随读数变化）。
WEIGHTED_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
RRF_K_GRID = [10, 20, 30, 60]
RRF_W_GRID = [0.25, 0.5, 0.75, 1.0]

SEMANTIC_CATEGORIES = ("语义问法", "同义改写", "高词面低相关干扰")
CHINESE_CATEGORIES = ("部分中文词", "中英混合")
IDENTIFIER_CATEGORIES = ("技术标识符",)
ALL_CATEGORIES = SEMANTIC_CATEGORIES + CHINESE_CATEGORIES + IDENTIFIER_CATEGORIES

CRITERIA = {
    "overall_recall": "整体 Recall@5 不低于纯向量与当前等权",
    "overall_mrr": "整体 MRR 不低于纯向量与当前等权",
    "semantic_recall": "语义问法、同义改写、高词面低相关干扰三类的 Recall@5 均不低于纯向量",
    "semantic_mrr": "语义问法、同义改写、高词面低相关干扰三类的 MRR 均不低于纯向量",
    "chinese_recall": "部分中文词与中英混合的 Recall@5 均不低于纯向量与当前等权",
    "chinese_mrr": "部分中文词与中英混合的 MRR 均不低于纯向量与当前等权",
    "identifier_recall": "技术标识符的 Recall@5 不低于纯向量与当前等权",
    "identifier_mrr": "技术标识符的 MRR 不低于纯向量与当前等权",
}

# 消融配置：同一份信号只换打分时的衰减/图开关。
ABLATION_CONFIGS = (
    ("service_parity", {"decay": True, "graph": True}),
    ("decay_off", {"decay": False, "graph": True}),
    ("decay_off_graph_off", {"decay": False, "graph": False}),
)


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def env_flag(env, name, default=False):
    """与服务端 `_env_flag` 同语义：未设置或空串取默认值。"""
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def env_number(env, name, default, cast):
    """与服务端 `_env_number` 同语义：未设置、空串或非法值取默认值。"""
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return cast(str(raw).strip())
    except (TypeError, ValueError):
        return default


def service_sections(env):
    """按 `server/main.py` 的 `DECAY_CONFIG` / `GRAPH_CONFIG` 形状读出两份配置段。"""
    decay = {
        "enabled": env_flag(env, "MEM0_DECAY_ENABLED", False),
        "halflife_days": env_number(env, "MEM0_DECAY_HALFLIFE_DAYS", 12.0, float),
        "strength_step_days": env_number(env, "MEM0_DECAY_STRENGTH_STEP_DAYS", 3.0, float),
        "access_cap": env_number(env, "MEM0_DECAY_ACCESS_CAP", 20, int),
        "floor": env_number(env, "MEM0_DECAY_FLOOR", 0.90, float),
        "cooldown_seconds": env_number(env, "MEM0_DECAY_COOLDOWN_SECONDS", 300.0, float),
    }
    graph = {
        "enabled": env_flag(env, "MEM0_GRAPH_ENABLED", False),
        "endpoint": env.get("MEM0_GRAPH_ENDPOINT") or "http://graph-bridge:8000",
        "weight": env_number(env, "MEM0_GRAPH_WEIGHT", 0.5, float),
        "max_facts": env_number(env, "MEM0_GRAPH_MAX_FACTS", 10, int),
        "timeout_seconds": env_number(env, "MEM0_GRAPH_TIMEOUT_SECONDS", 1.0, float),
        "include_invalidated": env_flag(env, "MEM0_GRAPH_INCLUDE_INVALIDATED", False),
        "queue_size": env_number(env, "MEM0_GRAPH_QUEUE_SIZE", 1000, int),
        "max_retries": env_number(env, "MEM0_GRAPH_MAX_RETRIES", 3, int),
        "retry_backoff_seconds": env_number(env, "MEM0_GRAPH_RETRY_BACKOFF_SECONDS", 5.0, float),
        "circuit_breaker_failures": env_number(env, "MEM0_GRAPH_CIRCUIT_BREAKER_FAILURES", 5, int),
        "circuit_cooldown_seconds": env_number(env, "MEM0_GRAPH_CIRCUIT_COOLDOWN_SECONDS", 60.0, float),
        "request_timeout_seconds": env_number(env, "MEM0_GRAPH_REQUEST_TIMEOUT_SECONDS", 120.0, float),
    }
    return decay, graph


def build_memory(path, env, decay, graph):
    """按服务端配置形状建一个 `Memory` 实例（本地目录 Qdrant + 真实嵌入服务）。"""
    config = {
        "version": "v1.1",
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": path, "collection_name": "memories", "embedding_model_dims": base_eval.DIMS},
        },
        "llm": {
            "provider": "openai",
            "config": {"api_key": "unused", "openai_base_url": "http://127.0.0.1:1/v1", "model": "unused"},
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "api_key": env.get("EMBEDDER_API_KEY", "ollama"),
                "openai_base_url": env.get("EMBEDDER_BASE_URL", "http://192.168.104.2:11434/v1"),
                "model": env.get("MEM0_DEFAULT_EMBEDDER_MODEL", "qwen3-embedding:4b"),
                "embedding_dims": base_eval.DIMS,
            },
        },
        "history_db_path": os.path.join(path, "history.db"),
        "decay": decay,
        "graph": graph,
    }
    memory = memory_main.Memory(base_eval.MemoryConfig(**config))
    memory.vector_store._bm25_encoder = False  # 哨兵：写入不落稀疏向量，稍后由回填写出
    return memory


def seed_with_vectors(memory, vectors, payloads):
    ids = [corpus.as_uuid(doc["key"]) for doc in corpus.CORPUS]
    memory.vector_store.insert(vectors, payloads, ids)
    return {corpus.as_uuid(doc["key"]): doc["key"] for doc in corpus.CORPUS}


def capture_signals(memory, query, filters, id_to_key):
    """按 `Memory._search_vector_store` 的步骤取两路信号与全部加成，不改候选预算。"""
    started = time.perf_counter()
    query_lemmatized = lemmatize_for_bm25(query)
    bm25_query_text = bm25_text.prepare_bm25_text(query_lemmatized)
    embed_started = time.perf_counter()
    embeddings = memory.embedding_model.embed(query, "search")
    embed_ms = (time.perf_counter() - embed_started) * 1000

    merged_filters = memory_main._with_bitemporal_filter(filters, None, False, False)
    sem_started = time.perf_counter()
    semantic_results = memory.vector_store.search(
        query=query, vectors=embeddings, top_k=INTERNAL_LIMIT, filters=merged_filters
    )
    semantic_ms = (time.perf_counter() - sem_started) * 1000

    kw_started = time.perf_counter()
    keyword_results = (
        memory.vector_store.keyword_search(query=query_lemmatized, top_k=INTERNAL_LIMIT, filters=merged_filters) or []
    )
    keyword_ms = (time.perf_counter() - kw_started) * 1000

    midpoint, steepness = get_bm25_params(query, lemmatized=query_lemmatized)
    bm25_scores = {}
    keyword_rank = {}
    for position, hit in enumerate(keyword_results, 1):
        mem_id = str(hit.id)
        keyword_rank[mem_id] = position
        raw = float(hit.score)
        if raw > 0:
            bm25_scores[mem_id] = normalize_bm25(raw, midpoint, steepness)

    candidates = []
    for mem in semantic_results:
        payload = mem.payload if hasattr(mem, "payload") else {}
        if memory_main._payload_is_expired(payload):
            continue
        candidates.append(
            {"id": str(mem.id), "key": id_to_key.get(str(mem.id)), "score": float(mem.score), "payload": payload}
        )

    query_entities = extract_entities(query)
    entity_boosts = memory._compute_entity_boosts(query_entities, filters) if query_entities else {}
    decay_factors = memory._decay_factors([{"id": c["id"], "payload": c["payload"]} for c in candidates])
    graph_boosts, graph_facts, graph_status = memory_main._compute_graph_hits(memory, query, candidates, filters)

    signal_ms = (time.perf_counter() - started) * 1000
    return {
        "candidates": candidates,
        "bm25_scores": bm25_scores,
        "keyword_rank": keyword_rank,
        "entity_boosts": entity_boosts,
        "decay_factors": decay_factors,
        "graph_boosts": graph_boosts,
        "graph_facts": graph_facts,
        "meta": {
            "query_lemmatized": query_lemmatized,
            "bm25_query_text": bm25_query_text,
            "param_term_count": len(query_lemmatized.split()) if query_lemmatized else 1,
            "midpoint": midpoint,
            "steepness": steepness,
            "semantic_pool_size": len(semantic_results),
            "keyword_pool_size": len(keyword_results),
            "candidate_count": len(candidates),
            "has_bm25_signal": bool(bm25_scores),
            "graph_status": graph_status,
            "decay_weight_range": (
                [
                    round(min(v["decay_weight"] for v in decay_factors.values()), 6),
                    round(max(v["decay_weight"] for v in decay_factors.values()), 6),
                ]
                if decay_factors
                else None
            ),
        },
        "timings": {"embed_ms": embed_ms, "semantic_ms": semantic_ms, "keyword_ms": keyword_ms, "signal_ms": signal_ms},
    }


def _ranking(rows):
    ordered = sorted(rows, key=lambda item: item["score"], reverse=True)
    return ordered[:RETURN_TOP_K]


def _decay_multiplier(signals, mem_id, use_decay):
    """时间因子是融合完成后的乘法因子；关闭时返回 None（等价于 1）。"""
    if not use_decay:
        return None
    factors = signals.get("decay_factors")
    if not factors:
        return None
    entry = factors.get(mem_id)
    return float(entry.get("decay_weight", 1.0)) if entry else None


def _entity_boost(signals, mem_id):
    return float((signals.get("entity_boosts") or {}).get(mem_id, 0.0))


def _graph_boost(signals, mem_id, use_graph):
    if not use_graph:
        return 0.0
    return float((signals.get("graph_boosts") or {}).get(mem_id, 0.0))


def run_vector_only(signals, use_decay=True, use_graph=True):
    has_entity = bool(signals.get("entity_boosts"))
    has_graph = use_graph and bool(signals.get("graph_boosts"))
    max_possible = 1.0 + (0.5 if has_entity else 0.0) + (0.5 if has_graph else 0.0)
    rows = []
    for candidate in signals["candidates"]:
        if candidate["score"] < THRESHOLD:
            continue
        mem_id = candidate["id"]
        raw = candidate["score"] + _entity_boost(signals, mem_id) + _graph_boost(signals, mem_id, use_graph)
        combined = min(raw / max_possible, 1.0)
        decay = _decay_multiplier(signals, mem_id, use_decay)
        final = combined if decay is None else combined * decay
        rows.append({"id": mem_id, "score": final})
    return _ranking(rows)


def run_equal_weight(signals, use_decay=True, use_graph=True):
    scored = score_and_rank(
        semantic_results=signals["candidates"],
        bm25_scores=signals["bm25_scores"],
        entity_boosts=signals["entity_boosts"],
        threshold=THRESHOLD,
        top_k=RETURN_TOP_K,
        explain=False,
        decay_factors=signals["decay_factors"] if use_decay else None,
        graph_boosts=signals["graph_boosts"] if use_graph else None,
        graph_facts=signals["graph_facts"] if use_graph else None,
    )
    return [{"id": str(row["id"]), "score": float(row["score"])} for row in scored]


def run_weighted(signals, lam, use_decay=True, use_graph=True):
    """加权融合：把等权融合里的 BM25 权重从 1 换成 λ，分母同步改写。"""
    bm25_scores = signals["bm25_scores"]
    has_bm25 = bool(bm25_scores)
    has_entity = bool(signals.get("entity_boosts"))
    has_graph = use_graph and bool(signals.get("graph_boosts"))
    max_possible = (
        1.0
        + (lam if has_bm25 else 0.0)
        + (0.5 if has_entity else 0.0)
        + (0.5 if has_graph else 0.0)
    )
    rows = []
    for candidate in signals["candidates"]:
        if candidate["score"] < THRESHOLD:
            continue
        mem_id = candidate["id"]
        raw = (
            candidate["score"]
            + lam * bm25_scores.get(mem_id, 0.0)
            + _entity_boost(signals, mem_id)
            + _graph_boost(signals, mem_id, use_graph)
        )
        combined = min(raw / max_possible, 1.0)
        decay = _decay_multiplier(signals, mem_id, use_decay)
        final = combined if decay is None else combined * decay
        rows.append({"id": mem_id, "score": final})
    return _ranking(rows)


def run_rrf(signals, k, weight, use_decay=True, use_graph=True):
    """倒数排名融合：语义名次取候选池顺序，关键词名次取关键词一路命中顺序。"""
    keyword_rank = signals["keyword_rank"]
    rows = []
    for position, candidate in enumerate(signals["candidates"], 1):
        if candidate["score"] < THRESHOLD:
            continue
        mem_id = candidate["id"]
        score = 1.0 / (k + position)
        kw_rank = keyword_rank.get(mem_id)
        if kw_rank is not None:
            score += weight / (k + kw_rank)
        decay = _decay_multiplier(signals, mem_id, use_decay)
        final = score if decay is None else score * decay
        rows.append({"id": mem_id, "score": final})
    return _ranking(rows)


def evaluate_strategy(records, strategy, scorer):
    """对一份已采集信号的查询集跑一个策略，返回逐条名次、命中与耗时。"""
    rows = []
    for record in records:
        started = time.perf_counter()
        ranking = scorer(record["signals"])
        fusion_ms = (time.perf_counter() - started) * 1000
        ids = [item["id"] for item in ranking]
        target_id = corpus.as_uuid(record["spec"]["target"])
        position = ids.index(target_id) + 1 if target_id in ids else None
        hit5 = position is not None and position <= 5
        rows.append(
            {
                "key": record["spec"]["key"],
                "topic": record["spec"]["topic"],
                "category": record["spec"]["category"],
                "split": corpus.TOPIC_SPLIT[record["spec"]["topic"]],
                "target": record["spec"]["target"],
                "strategy": strategy,
                "rank": position,
                "hit5": hit5,
                "rr": (1.0 / position) if hit5 else 0.0,
                "top1": record["id_to_key"].get(ids[0]) if ids else None,
                "fusion_ms": fusion_ms,
                "signal_ms": record["timings"]["signal_ms"],
            }
        )
    return rows


def hit_rate(rows):
    return sum(1 for r in rows if r["hit5"]) / len(rows) if rows else 0.0


def mrr(rows):
    return sum(r["rr"] for r in rows) / len(rows) if rows else 0.0


def bucket_metrics(rows, with_ci=True):
    n = len(rows)
    if not n:
        return {}
    out = {
        "n": n,
        "hits": sum(1 for r in rows if r["hit5"]),
        "recall_at_5": round(hit_rate(rows), 4),
        "mrr": round(mrr(rows), 4),
        "latency_ms_median": round(statistics.median(r["signal_ms"] + r["fusion_ms"] for r in rows), 2),
        "fusion_ms_median": round(statistics.median(r["fusion_ms"] for r in rows), 4),
    }
    if with_ci:
        rng = random.Random(BOOTSTRAP_SEED)
        recalls, mrrs = [], []
        for _ in range(BOOTSTRAP_ROUNDS):
            sample = [rows[rng.randrange(n)] for _ in range(n)]
            recalls.append(sum(1 for r in sample if r["hit5"]) / n)
            mrrs.append(sum(r["rr"] for r in sample) / n)
        recalls.sort()
        mrrs.sort()
        out["recall_at_5_ci95"] = [round(recalls[int(0.025 * BOOTSTRAP_ROUNDS)], 3), round(recalls[int(0.975 * BOOTSTRAP_ROUNDS)], 3)]
        out["mrr_ci95"] = [round(mrrs[int(0.025 * BOOTSTRAP_ROUNDS)], 3), round(mrrs[int(0.975 * BOOTSTRAP_ROUNDS)], 3)]
    return out


def paired_delta(rows, baseline_rows, with_ci=True):
    """相对基线的成对差值（同一条查询一一对应）。"""
    assert [r["key"] for r in rows] == [r["key"] for r in baseline_rows]
    n = len(rows)
    d_recall = sum((1 if r["hit5"] else 0) - (1 if b["hit5"] else 0) for r, b in zip(rows, baseline_rows)) / n
    d_mrr = sum(r["rr"] - b["rr"] for r, b in zip(rows, baseline_rows)) / n
    out = {"delta_recall_at_5": round(d_recall, 4), "delta_mrr": round(d_mrr, 4)}
    if with_ci:
        rng = random.Random(BOOTSTRAP_SEED + 1)
        pairs = list(zip(rows, baseline_rows))
        dr, dm = [], []
        for _ in range(BOOTSTRAP_ROUNDS):
            sample = [pairs[rng.randrange(n)] for _ in range(n)]
            dr.append(sum((1 if r["hit5"] else 0) - (1 if b["hit5"] else 0) for r, b in sample) / n)
            dm.append(sum(r["rr"] - b["rr"] for r, b in sample) / n)
        dr.sort()
        dm.sort()
        out["delta_recall_at_5_ci95"] = [round(dr[int(0.025 * BOOTSTRAP_ROUNDS)], 3), round(dr[int(0.975 * BOOTSTRAP_ROUNDS)], 3)]
        out["delta_mrr_ci95"] = [round(dm[int(0.025 * BOOTSTRAP_ROUNDS)], 3), round(dm[int(0.975 * BOOTSTRAP_ROUNDS)], 3)]
    return out


def _capped_rank(row):
    """5 名以外（含未进返回列表）一律记为第 6 名，用于逐条升降对比。"""
    if row["rank"] is None or row["rank"] > 5:
        return 6
    return row["rank"]


def rank_changes(rows, baseline_rows):
    improved, degraded, unchanged = [], [], 0
    for row, base in zip(rows, baseline_rows):
        old = _capped_rank(base)
        new = _capped_rank(row)
        if new < old:
            improved.append({"key": row["key"], "category": row["category"], "from": base["rank"], "to": row["rank"]})
        elif new > old:
            degraded.append({"key": row["key"], "category": row["category"], "from": base["rank"], "to": row["rank"]})
        else:
            unchanged += 1
    return {"improved": improved, "degraded": degraded, "unchanged": unchanged}


def group_summary(rows):
    categories = sorted({r["category"] for r in rows})
    return {
        "overall": bucket_metrics(rows),
        "by_category": {category: bucket_metrics([r for r in rows if r["category"] == category]) for category in categories},
    }


def criteria_checks(rows, base_rows, equal_rows):
    """按冻结判据同时核对 Recall@5 与 MRR（分桶与整体）。"""
    checks = {}

    def recall_of(subset, category):
        return hit_rate([r for r in subset if r["category"] == category])

    def mrr_of(subset, category):
        return mrr([r for r in subset if r["category"] == category])

    checks["overall_recall"] = hit_rate(rows) >= hit_rate(base_rows) and hit_rate(rows) >= hit_rate(equal_rows)
    checks["overall_mrr"] = mrr(rows) >= mrr(base_rows) and mrr(rows) >= mrr(equal_rows)
    for category in SEMANTIC_CATEGORIES:
        checks[f"semantic_recall:{category}"] = recall_of(rows, category) >= recall_of(base_rows, category)
    for category in SEMANTIC_CATEGORIES:
        checks[f"semantic_mrr:{category}"] = mrr_of(rows, category) >= mrr_of(base_rows, category)
    for category in CHINESE_CATEGORIES:
        value = recall_of(rows, category)
        checks[f"chinese_recall:{category}"] = value >= recall_of(base_rows, category) and value >= recall_of(equal_rows, category)
    for category in CHINESE_CATEGORIES:
        value = mrr_of(rows, category)
        checks[f"chinese_mrr:{category}"] = value >= mrr_of(base_rows, category) and value >= mrr_of(equal_rows, category)
    for category in IDENTIFIER_CATEGORIES:
        value = recall_of(rows, category)
        checks[f"identifier_recall:{category}"] = value >= recall_of(base_rows, category) and value >= recall_of(equal_rows, category)
    for category in IDENTIFIER_CATEGORIES:
        value = mrr_of(rows, category)
        checks[f"identifier_mrr:{category}"] = value >= mrr_of(base_rows, category) and value >= mrr_of(equal_rows, category)
    return all(checks.values()), checks


def semantic_group_metrics(rows):
    group = [r for r in rows if r["category"] in SEMANTIC_CATEGORIES]
    return round(hit_rate(group), 4), round(mrr(group), 4)


def freeze_check():
    """核对语料文件哈希与本目录 FREEZE.json 一致。"""
    freeze_path = _HERE / "FREEZE.json"
    corpus_path = _HERE / "fusion_reselection_corpus.py"
    actual = sha256_file(corpus_path)
    if not freeze_path.exists():
        return {"corpus_sha256": actual, "frozen_sha256": None, "freeze_verified": False}
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    return {
        "corpus_sha256": actual,
        "frozen_sha256": frozen.get("corpus_sha256"),
        "freeze_verified": actual == frozen.get("corpus_sha256"),
        "frozen_at": frozen.get("frozen_at"),
    }


def main():
    parser = argparse.ArgumentParser(description="服务同构配置下四种融合策略的复核评测")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / "server" / ".env"))
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    env = base_eval.load_env(args.env_file) if os.path.exists(args.env_file) else {}
    decay, graph = service_sections(env)
    workdir = args.workdir or tempfile.mkdtemp(prefix="fusion_reselection_probe_")
    filters = {"user_id": corpus.TENANT}
    freeze = freeze_check()
    spacy_spec = importlib.util.find_spec("spacy")

    emit(
        {
            "probe": "setup",
            "workdir": workdir,
            "docs": len(corpus.CORPUS),
            "queries": len(corpus.QUERIES),
            "topic_split": corpus.TOPIC_SPLIT,
            "categories": sorted({q["category"] for q in corpus.QUERIES}),
            **freeze,
            "service_defaults": {
                "return_top_k": RETURN_TOP_K,
                "threshold": THRESHOLD,
                "internal_limit": INTERNAL_LIMIT,
                "decay": decay,
                "graph": graph,
            },
            "env_probe": {
                "env_file": args.env_file,
                "spacy_available": spacy_spec is not None,
                "embeddings_dims": base_eval.DIMS,
            },
            "weighted_grid": WEIGHTED_GRID,
            "rrf_k_grid": RRF_K_GRID,
            "rrf_w_grid": RRF_W_GRID,
            "criteria": CRITERIA,
            "ablation_configs": [name for name, _ in ABLATION_CONFIGS],
            "latency_repeats": LATENCY_REPEATS,
            "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        }
    )
    if not freeze["freeze_verified"]:
        raise SystemExit("corpus freeze mismatch: refusing to run strategies")

    # 夹具：两份同源集合共用同一批稠密向量与 payload；一份无稀疏向量，一份按当前编码回填。
    embedder = base_eval.OpenAIEmbedding(
        base_eval.BaseEmbedderConfig(
            model=env.get("MEM0_DEFAULT_EMBEDDER_MODEL", "qwen3-embedding:4b"),
            api_key=env.get("EMBEDDER_API_KEY", "ollama"),
            openai_base_url=env.get("EMBEDDER_BASE_URL", "http://192.168.104.2:11434/v1"),
            embedding_dims=base_eval.DIMS,
        )
    )
    texts = [doc["data"] for doc in corpus.CORPUS]
    doc_vectors = embedder.embed_batch(texts, "add")
    seeded_at = datetime.now(timezone.utc)
    payloads = [corpus.payload_for(doc, seeded_at) for doc in corpus.CORPUS]
    ages = [corpus.age_days_for(doc["key"]) for doc in corpus.CORPUS]

    vector_only_memory = build_memory(os.path.join(workdir, "vector_only"), env, decay, graph)
    id_to_key = seed_with_vectors(vector_only_memory, doc_vectors, payloads)

    hybrid_memory = build_memory(os.path.join(workdir, "hybrid"), env, decay, graph)
    seed_with_vectors(hybrid_memory, doc_vectors, payloads)
    encoder = base_eval.make_encoder()
    hybrid_memory.vector_store._bm25_encoder = encoder
    backfill = base_eval.backfill_bm25(
        hybrid_memory.vector_store.client, hybrid_memory.vector_store.collection_name, encoder, batch_size=16
    )
    emit(
        {
            "probe": "fixture",
            "seeded_at": seeded_at.isoformat(),
            "age_days_range": [round(min(ages), 1), round(max(ages), 1)],
            "age_days_mean": round(sum(ages) / len(ages), 2),
            "backfill": backfill,
            "decay_enabled": decay["enabled"],
            "graph_enabled": graph["enabled"],
            "graph_endpoint": graph["endpoint"],
        }
    )

    # 冻结集合快照：检索返回后的异步访问足迹写入替换成本地记录器（打分发生在写入之前）。
    original_reinforce = memory_main._reinforce_search_hits
    frozen_calls = []

    def frozen_reinforce(memory, results):
        frozen_calls.append(len(results))

    memory_main._reinforce_search_hits = frozen_reinforce

    records = []
    path_checks = {"equal_weight_matches_real": 0, "pure_vector_matches_real": 0, "total": 0}
    mismatch_examples = []
    score_deltas = []
    graph_statuses = {}
    decay_without_boost = 0
    entity_nonempty = 0

    for spec in corpus.QUERIES:
        signals = capture_signals(hybrid_memory, spec["query"], filters, id_to_key)
        status = signals["meta"]["graph_status"]
        graph_statuses[status] = graph_statuses.get(status, 0) + 1
        if signals["decay_factors"] and not (signals["graph_boosts"] or {}):
            decay_without_boost += 1
        if signals["entity_boosts"]:
            entity_nonempty += 1

        real_hybrid_ms = []
        real_hybrid = None
        for _ in range(LATENCY_REPEATS):
            started = time.perf_counter()
            response = hybrid_memory.search(spec["query"], top_k=RETURN_TOP_K, filters=filters, explain=True)
            real_hybrid_ms.append((time.perf_counter() - started) * 1000)
            if real_hybrid is None:
                real_hybrid = response["results"]

        real_vector_ms = []
        real_vector = None
        for _ in range(LATENCY_REPEATS):
            started = time.perf_counter()
            response = vector_only_memory.search(spec["query"], top_k=RETURN_TOP_K, filters=filters)
            real_vector_ms.append((time.perf_counter() - started) * 1000)
            if real_vector is None:
                real_vector = response["results"]

        path_checks["total"] += 1
        equal_ranking = run_equal_weight(signals)
        equal_ids = [item["id"] for item in equal_ranking]
        real_hybrid_ids = [str(item["id"]) for item in real_hybrid]
        if equal_ids == real_hybrid_ids:
            path_checks["equal_weight_matches_real"] += 1
        elif len(mismatch_examples) < 5:
            mismatch_examples.append(
                {
                    "kind": "equal_weight",
                    "key": spec["key"],
                    "replay_top": [id_to_key.get(i) for i in equal_ids[:5]],
                    "real_top": [id_to_key.get(i) for i in real_hybrid_ids[:5]],
                }
            )
        real_hybrid_scores = {str(item["id"]): float(item["score"]) for item in real_hybrid}
        score_deltas.extend(
            abs(item["score"] - real_hybrid_scores[item["id"]]) for item in equal_ranking if item["id"] in real_hybrid_scores
        )

        vector_ranking = run_vector_only(signals)
        vector_ids = [item["id"] for item in vector_ranking]
        real_vector_ids = [str(item["id"]) for item in real_vector]
        if vector_ids == real_vector_ids:
            path_checks["pure_vector_matches_real"] += 1
        elif len(mismatch_examples) < 5:
            mismatch_examples.append(
                {
                    "kind": "vector_only",
                    "key": spec["key"],
                    "replay_top": [id_to_key.get(i) for i in vector_ids[:5]],
                    "real_top": [id_to_key.get(i) for i in real_vector_ids[:5]],
                }
            )
        real_vector_scores = {str(item["id"]): float(item["score"]) for item in real_vector}
        score_deltas.extend(
            abs(item["score"] - real_vector_scores[item["id"]]) for item in vector_ranking if item["id"] in real_vector_scores
        )

        records.append(
            {
                "spec": spec,
                "signals": signals,
                "id_to_key": id_to_key,
                "real_latency": {
                    "hybrid_ms_median": round(statistics.median(real_hybrid_ms), 2),
                    "vector_ms_median": round(statistics.median(real_vector_ms), 2),
                },
                "timings": signals["timings"],
            }
        )
    path_checks["mismatch_examples"] = mismatch_examples
    path_checks["score_max_abs_delta"] = round(max(score_deltas), 8) if score_deltas else None
    path_checks["graph_status_counts"] = graph_statuses
    path_checks["decay_factor_present_queries"] = decay_without_boost
    path_checks["entity_boost_nonempty_queries"] = entity_nonempty
    emit({"probe": "path_check", **path_checks})

    # 快照核对：同一查询重复时名次相同；未打补丁的检索返回后会写出访问足迹。
    repeat_a = [str(item["id"]) for item in hybrid_memory.search(corpus.QUERIES[0]["query"], top_k=RETURN_TOP_K, filters=filters)["results"]]
    repeat_b = [str(item["id"]) for item in hybrid_memory.search(corpus.QUERIES[0]["query"], top_k=RETURN_TOP_K, filters=filters)["results"]]
    memory_main._reinforce_search_hits = original_reinforce
    footprint_memory = build_memory(os.path.join(workdir, "footprint_check"), env, decay, graph)
    footprint_docs = corpus.CORPUS[:5]
    footprint_ids = [corpus.as_uuid(doc["key"]) for doc in footprint_docs]
    footprint_memory.vector_store.insert(
        doc_vectors[:5], [corpus.payload_for(doc, seeded_at) for doc in footprint_docs], footprint_ids
    )
    footprint_memory.vector_store._bm25_encoder = base_eval.make_encoder()
    base_eval.backfill_bm25(
        footprint_memory.vector_store.client, footprint_memory.vector_store.collection_name, footprint_memory.vector_store._bm25_encoder, batch_size=8
    )
    footprint_response = footprint_memory.search(corpus.QUERIES[0]["query"], top_k=RETURN_TOP_K, filters=filters)
    footprint_hit = str(footprint_response["results"][0]["id"])
    time.sleep(0.5)
    footprint_point = footprint_memory.vector_store.client.retrieve(
        collection_name=footprint_memory.vector_store.collection_name, ids=[footprint_hit], with_payload=True
    )[0].payload
    emit(
        {
            "probe": "snapshot_check",
            "patched_repeat_identical": repeat_a == repeat_b,
            "frozen_reinforce_calls": len(frozen_calls),
            "unpatched_footprint_written": bool(footprint_point.get("last_accessed")),
            "unpatched_access_count": footprint_point.get("access_count"),
            "unpatched_last_accessed_set": footprint_point.get("last_accessed") is not None,
        }
    )
    memory_main._reinforce_search_hits = frozen_reinforce

    tuning_records = [r for r in records if corpus.TOPIC_SPLIT[r["spec"]["topic"]] == "tuning"]
    holdout_records = [r for r in records if corpus.TOPIC_SPLIT[r["spec"]["topic"]] == "holdout"]

    tuning_base = evaluate_strategy(tuning_records, "vector_only", run_vector_only)
    tuning_equal = evaluate_strategy(tuning_records, "equal_weight", run_equal_weight)

    def grid_entry(strategy, params, rows):
        ok, checks = criteria_checks(rows, tuning_base, tuning_equal)
        semantic_recall, semantic_mrr = semantic_group_metrics(rows)
        return {
            "strategy": strategy,
            **params,
            "admitted": ok,
            "checks": checks,
            "overall": bucket_metrics(rows, with_ci=False),
            "semantic_recall": semantic_recall,
            "semantic_mrr": semantic_mrr,
        }

    weighted_scores = [
        grid_entry("weighted", {"lambda": lam}, evaluate_strategy(tuning_records, f"weighted:{lam}", lambda s, lam=lam: run_weighted(s, lam)))
        for lam in WEIGHTED_GRID
    ]
    rrf_scores = [
        grid_entry(
            "rrf",
            {"k": k, "weight": weight},
            evaluate_strategy(tuning_records, f"rrf:k={k},w={weight}", lambda s, k=k, w=weight: run_rrf(s, k, w)),
        )
        for k in RRF_K_GRID
        for weight in RRF_W_GRID
    ]
    emit(
        {
            "probe": "tuning",
            "baseline_vector": {
                "overall": bucket_metrics(tuning_base, with_ci=False),
                "by_category": {
                    c: bucket_metrics([r for r in tuning_base if r["category"] == c], with_ci=False) for c in ALL_CATEGORIES
                },
            },
            "equal_weight": {
                "overall": bucket_metrics(tuning_equal, with_ci=False),
                "by_category": {
                    c: bucket_metrics([r for r in tuning_equal if r["category"] == c], with_ci=False) for c in ALL_CATEGORIES
                },
            },
            "weighted_grid": weighted_scores,
            "rrf_grid": rrf_scores,
        }
    )

    def pick(entries, param_keys):
        """每个策略族产出一个参数点：优先判据全达标，再按目标排序，同分取更小参数。"""
        ranked = sorted(
            entries,
            key=lambda e: (
                -sum(1 for ok in e["checks"].values() if ok),
                -e["overall"]["recall_at_5"],
                -e["overall"]["mrr"],
                -e["semantic_recall"],
                -e["semantic_mrr"],
                tuple(e[key] for key in param_keys),
            ),
        )
        return ranked[0]

    chosen_weighted = pick(weighted_scores, ["lambda"])
    chosen_rrf = pick(rrf_scores, ["k", "weight"])
    emit(
        {
            "probe": "selection",
            "rule": "只看 tuning 主题：优先取判据全达标的点，按达标条数、整体 Recall@5、整体 MRR、语义类 Recall@5、语义类 MRR 排序，同分取参数更小的点（weighted 取更小 λ，rrf 取更小 k 再更小 w）；没有全达标点时也按同序产出一点并标 admitted=false",
            "weighted": chosen_weighted,
            "rrf": chosen_rrf,
        }
    )

    lam = chosen_weighted["lambda"]
    k_value = chosen_rrf["k"]
    w_value = chosen_rrf["weight"]

    strategies = [
        ("vector_only", run_vector_only),
        ("equal_weight", run_equal_weight),
        ("weighted", lambda s, lam=lam: run_weighted(s, lam)),
        ("rrf", lambda s, k=k_value, w=w_value: run_rrf(s, k, w)),
    ]
    strategy_labels = {
        "vector_only": "纯向量",
        "equal_weight": "当前等权",
        "weighted": f"加权 λ={lam}",
        "rrf": f"RRF k={k_value},w={w_value}",
    }

    per_query = []
    summaries = {}
    deltas = {}
    changes = {}
    latencies = {}
    holdout_rows = {}
    for split, split_records in (("tuning", tuning_records), ("holdout", holdout_records)):
        split_rows = {}
        for name, scorer in strategies:
            rows = evaluate_strategy(split_records, name, scorer)
            split_rows[name] = rows
            if split == "holdout":
                holdout_rows[name] = rows
            per_query.extend(
                {
                    "split": split,
                    "key": r["key"],
                    "category": r["category"],
                    "target": r["target"],
                    "strategy": name,
                    "rank": r["rank"],
                    "hit5": r["hit5"],
                    "top1": r["top1"],
                }
                for r in rows
            )
            real_key = "vector" if name == "vector_only" else ("hybrid" if name == "equal_weight" else None)
            real_latency = (
                round(statistics.median(r["real_latency"][f"{real_key}_ms_median"] for r in split_records), 2)
                if real_key
                else None
            )
            latencies.setdefault(split, {})[name] = {
                "signal_ms_median": round(statistics.median(r["signal_ms"] for r in rows), 2),
                "fusion_ms_median": round(statistics.median(r["fusion_ms"] for r in rows), 4),
                "fusion_ms_total": round(sum(r["fusion_ms"] for r in rows), 3),
                "signal_plus_fusion_ms_median": round(
                    statistics.median(r["signal_ms"] + r["fusion_ms"] for r in rows), 2
                ),
                "real_path_ms_median_of_medians": real_latency,
            }
        baseline = split_rows["vector_only"]
        equal = split_rows["equal_weight"]
        for name, rows in split_rows.items():
            summaries.setdefault(split, {})[name] = group_summary(rows)
            deltas.setdefault(split, {})[name] = {
                "vs_vector_only": {
                    "overall": paired_delta(rows, baseline),
                    "by_category": {
                        c: paired_delta([r for r in rows if r["category"] == c], [r for r in baseline if r["category"] == c])
                        for c in ALL_CATEGORIES
                    },
                },
                "vs_equal_weight": {
                    "overall": paired_delta(rows, equal),
                    "by_category": {
                        c: paired_delta([r for r in rows if r["category"] == c], [r for r in equal if r["category"] == c])
                        for c in ALL_CATEGORIES
                    },
                },
            }
            if name != "vector_only":
                changes.setdefault(split, {})[name] = {
                    "vs_vector_only": rank_changes(rows, baseline),
                    "vs_equal_weight": rank_changes(rows, equal),
                }

    for split in ("tuning", "holdout"):
        emit({"probe": "summary", "split": split, "labels": strategy_labels, "strategies": summaries[split]})
        emit({"probe": "deltas", "split": split, "strategies": deltas[split]})
        emit({"probe": "rank_changes", "split": split, "strategies": changes[split]})
        emit({"probe": "latency", "split": split, "strategies": latencies[split]})

    # holdout 判据对照（按冻结判据逐条给出通过与否，不降低阈值）。
    verdict = {}
    base_rows = holdout_rows["vector_only"]
    equal_rows = holdout_rows["equal_weight"]
    for name, _ in strategies:
        if name == "vector_only":
            continue
        ok, checks = criteria_checks(holdout_rows[name], base_rows, equal_rows)
        verdict[name] = {"passed": ok, "checks": checks}
    emit({"probe": "verdict", "split": "holdout", "criteria": CRITERIA, "strategies": verdict})

    # 消融：同一份信号只换打分时的衰减/图开关，看判据结论是否随配置变化。
    def ablation_scorers(flags):
        decay_on = flags["decay"]
        graph_on = flags["graph"]

        def vector(s):
            return run_vector_only(s, use_decay=decay_on, use_graph=graph_on)

        def equal(s):
            return run_equal_weight(s, use_decay=decay_on, use_graph=graph_on)

        def weighted(s):
            return run_weighted(s, lam, use_decay=decay_on, use_graph=graph_on)

        def rrf(s):
            return run_rrf(s, k_value, w_value, use_decay=decay_on, use_graph=graph_on)

        return {"vector_only": vector, "equal_weight": equal, "weighted": weighted, "rrf": rrf}

    ablation = {}
    for config_name, flags in ABLATION_CONFIGS:
        rows_by_strategy = {}
        scorers = ablation_scorers(flags)
        for name in ("vector_only", "equal_weight", "weighted", "rrf"):
            rows_by_strategy[name] = evaluate_strategy(holdout_records, name, scorers[name])
        ablation_base = rows_by_strategy["vector_only"]
        ablation_equal = rows_by_strategy["equal_weight"]
        entry = {"flags": flags, "strategies": {}}
        for name in ("vector_only", "equal_weight", "weighted", "rrf"):
            rows = rows_by_strategy[name]
            if name == "vector_only":
                entry["strategies"][name] = {"overall": bucket_metrics(rows, with_ci=False)}
                continue
            ok, checks = criteria_checks(rows, ablation_base, ablation_equal)
            entry["strategies"][name] = {
                "overall": bucket_metrics(rows, with_ci=False),
                "passed": ok,
                "failed_checks": sorted(k for k, v in checks.items() if not v),
            }
        ablation[config_name] = entry
    emit({"probe": "ablation", "split": "holdout", "configs": ablation})

    emit({"probe": "per_query", "rows": per_query})
    emit({"probe": "done"})


if __name__ == "__main__":
    main()
