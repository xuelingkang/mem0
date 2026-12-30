#!/usr/bin/env python3
"""四种融合策略在独立合成标注集上的对比实测。

同一份语料、同一套嵌入、同一候选预算（语义 top 60、关键词 top 60）、同一租户过滤：

  * `vector_only`：纯向量，候选按语义分排序后取 top 5；
  * `equal_weight`：当前真实路径 `Memory.search` 的等权融合 (`score_and_rank`)；
  * `weighted`：加权融合 `(semantic + λ·bm25_norm) / (1 + λ)`，λ 在 tuning 主题上选定；
  * `rrf`：倒数排名融合 `1/(k + rank_sem) + w/(k + rank_kw)`（未进关键词一路的候选只计语义项），
    k 与 w 在 tuning 主题上选定。

核对真实搜索路径：每条查询用 `Memory.search` 跑一次等权融合与一次纯向量（无稀疏向量集合），
与重放结果逐条比对 id 列表与分数。参数网格、选择规则与判据在代码里固定；holdout 主题不参与选参。

用法：
    python fusion_strategy_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BASE_EVIDENCE = _HERE.parent / "bm25-hybrid-evidence"
_REPO_ROOT = _HERE.parent.parent.parent
for entry in (str(_REPO_ROOT), str(_HERE), str(_BASE_EVIDENCE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import fusion_selection_corpus as corpus  # noqa: E402
import bm25_eval_probe as base_eval  # noqa: E402

from mem0.memory import main as memory_main  # noqa: E402
from mem0.utils import bm25_tokenization as bm25_text  # noqa: E402
from mem0.utils.entity_extraction import extract_entities  # noqa: E402
from mem0.utils.lemmatization import lemmatize_for_bm25  # noqa: E402
from mem0.utils.scoring import get_bm25_params, normalize_bm25, score_and_rank  # noqa: E402

TOP_K = 5
THRESHOLD = 0.1
INTERNAL_LIMIT = max(TOP_K * 4, 60)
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

CRITERIA = {
    "semantic_recall": "语义类（语义问法、同义改写、高词面低相关干扰）每一类的 Recall@5 不低于纯向量",
    "chinese_gain": "部分中文词与中英混合的 Recall@5 不低于当前等权融合，且不低于纯向量",
    "identifier_recall": "技术标识符的 Recall@5 不低于纯向量与当前等权融合",
}


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_memory(path, env):
    """按服务端配置形状建 `Memory` 实例（本地 Qdrant 目录 + 真实嵌入服务）。"""
    config = {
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
    }
    memory = memory_main.Memory(base_eval.MemoryConfig(**config))
    memory.vector_store._bm25_encoder = False  # 哨兵：写入不落稀疏向量
    return memory


def seed_with_vectors(memory, vectors):
    payloads = [corpus.payload_for(doc) for doc in corpus.CORPUS]
    ids = [corpus.as_uuid(doc["key"]) for doc in corpus.CORPUS]
    memory.vector_store.insert(vectors, payloads, ids)
    return {corpus.as_uuid(doc["key"]): doc["key"] for doc in corpus.CORPUS}


def capture_signals(memory, query, filters, id_to_key):
    """按 `Memory._search_vector_store` 的步骤取两路信号，不改变候选预算。"""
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
        candidates.append({"id": str(mem.id), "key": id_to_key.get(str(mem.id)), "score": float(mem.score)})

    query_entities = extract_entities(query)
    entity_boosts = memory._compute_entity_boosts(query_entities, filters) if query_entities else {}
    decay_factors = memory._decay_factors([{"id": c["id"], "payload": {"created_at": corpus.CREATED_AT}} for c in candidates])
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
            "max_possible_score": None
            if graph_boosts is None
            else 1.0
            + (1.0 if bm25_scores else 0.0)
            + (0.5 if entity_boosts else 0.0)
            + (0.5 if graph_boosts is not None else 0.0),
            "graph_status": graph_status,
        },
        "timings": {"embed_ms": embed_ms, "semantic_ms": semantic_ms, "keyword_ms": keyword_ms, "signal_ms": signal_ms},
    }


def _ranking(rows, top_k=TOP_K):
    ordered = sorted(rows, key=lambda item: item["score"], reverse=True)
    return [item["id"] for item in ordered[:top_k]], ordered


def run_vector_only(signals):
    rows = [
        {"id": c["id"], "score": c["score"]}
        for c in signals["candidates"]
        if c["score"] >= THRESHOLD
    ]
    return _ranking(rows)[0]


def run_equal_weight(signals):
    scored = score_and_rank(
        semantic_results=[
            {"id": c["id"], "score": c["score"], "payload": {"created_at": corpus.CREATED_AT}}
            for c in signals["candidates"]
        ],
        bm25_scores=signals["bm25_scores"],
        entity_boosts=signals["entity_boosts"],
        threshold=THRESHOLD,
        top_k=TOP_K,
        explain=True,
        decay_factors=signals["decay_factors"],
        graph_boosts=signals["graph_boosts"],
        graph_facts=signals["graph_facts"],
    )
    return [row["id"] for row in scored]


def run_weighted(signals, lam):
    """加权融合：`combined = (semantic + λ·bm25_norm) / (1 + λ)`；无关键词信号时分母为 1。"""
    has_bm25 = bool(signals["bm25_scores"])
    divisor = 1.0 + lam if has_bm25 else 1.0
    bm25_scores = signals["bm25_scores"]
    rows = []
    for candidate in signals["candidates"]:
        semantic = candidate["score"]
        if semantic < THRESHOLD:
            continue
        mem_id = candidate["id"]
        combined = (semantic + lam * bm25_scores.get(mem_id, 0.0)) / divisor
        decay = signals["decay_factors"].get(mem_id) if signals["decay_factors"] else None
        final = combined if decay is None else combined * float(decay.get("decay_weight", 1.0))
        rows.append({"id": mem_id, "score": final})
    return _ranking(rows)[0]


def run_rrf(signals, k, weight):
    """倒数排名融合：语义名次来自候选池顺序，关键词名次来自关键词一路的命中顺序。"""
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
        decay = signals["decay_factors"].get(mem_id) if signals["decay_factors"] else None
        final = score if decay is None else score * float(decay.get("decay_weight", 1.0))
        rows.append({"id": mem_id, "score": final})
    return _ranking(rows)[0]


def evaluate_strategy(records, strategy, scorer):
    """对一份（已采集信号的）查询集跑一个策略，返回逐条名次与耗时。"""
    rows = []
    for record in records:
        started = time.perf_counter()
        ids = scorer(record["signals"])
        fusion_ms = (time.perf_counter() - started) * 1000
        target_id = corpus.as_uuid(record["spec"]["target"])
        rank = ids.index(target_id) + 1 if target_id in ids else None
        rows.append(
            {
                "key": record["spec"]["key"],
                "topic": record["spec"]["topic"],
                "category": record["spec"]["category"],
                "split": corpus.TOPIC_SPLIT[record["spec"]["topic"]],
                "target": record["spec"]["target"],
                "strategy": strategy,
                "rank": rank,
                "hit5": rank is not None,
                "rr": (1.0 / rank) if rank else 0.0,
                "top1": record["id_to_key"].get(ids[0]) if ids else None,
                "fusion_ms": fusion_ms,
                "signal_ms": record["timings"]["signal_ms"],
            }
        )
    return rows


def bucket_metrics(rows, with_ci=True):
    n = len(rows)
    if not n:
        return {}
    recall = sum(1 for r in rows if r["hit5"]) / n
    mrr = sum(r["rr"] for r in rows) / n
    out = {
        "n": n,
        "recall_at_5": round(recall, 3),
        "mrr": round(mrr, 3),
        "latency_ms_median": round(statistics.median(r["signal_ms"] + r["fusion_ms"] for r in rows), 2),
        "fusion_ms_median": round(statistics.median(r["fusion_ms"] for r in rows), 4),
        "hits": sum(1 for r in rows if r["hit5"]),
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
    out = {"delta_recall_at_5": round(d_recall, 3), "delta_mrr": round(d_mrr, 3)}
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


def rank_changes(rows, baseline_rows):
    improved, degraded, unchanged = [], [], 0
    for row, base in zip(rows, baseline_rows):
        old = base["rank"] if base["rank"] is not None else TOP_K + 1
        new = row["rank"] if row["rank"] is not None else TOP_K + 1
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


def category_recall(rows, categories):
    subset = [r for r in rows if r["category"] in categories]
    return sum(1 for r in subset if r["hit5"]) / len(subset) if subset else None


def main():
    parser = argparse.ArgumentParser(description="四种融合策略的对比实测")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / "server" / ".env"))
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    env = base_eval.load_env(args.env_file) if os.path.exists(args.env_file) else {}
    workdir = args.workdir or tempfile.mkdtemp(prefix="fusion_strategy_probe_")
    filters = {"user_id": corpus.TENANT}
    corpus_path = Path(__file__).resolve().parent / "fusion_selection_corpus.py"

    emit(
        {
            "probe": "setup",
            "workdir": workdir,
            "docs": len(corpus.CORPUS),
            "queries": len(corpus.QUERIES),
            "topic_split": corpus.TOPIC_SPLIT,
            "categories": sorted({q["category"] for q in corpus.QUERIES}),
            "corpus_sha256": sha256_file(corpus_path),
            "top_k": TOP_K,
            "threshold": THRESHOLD,
            "internal_limit": INTERNAL_LIMIT,
            "weighted_grid": WEIGHTED_GRID,
            "rrf_k_grid": RRF_K_GRID,
            "rrf_w_grid": RRF_W_GRID,
            "criteria": CRITERIA,
            "latency_repeats": LATENCY_REPEATS,
            "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        }
    )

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

    vector_only_memory = build_memory(os.path.join(workdir, "vector_only"), env)
    id_to_key = seed_with_vectors(vector_only_memory, doc_vectors)
    vector_only_memory.vector_store._bm25_encoder = False

    hybrid_memory = build_memory(os.path.join(workdir, "hybrid_v2"), env)
    seed_with_vectors(hybrid_memory, doc_vectors)
    encoder = base_eval.make_encoder()
    hybrid_memory.vector_store._bm25_encoder = encoder
    backfill = base_eval.backfill_bm25(
        hybrid_memory.vector_store.client, hybrid_memory.vector_store.collection_name, encoder, batch_size=16
    )
    emit({"probe": "fixture", "backfill": backfill})

    # 信号采集与真实路径核对。
    records = []
    path_checks = {"equal_weight_matches_real": 0, "pure_vector_matches_real": 0, "total": 0}
    mismatch_examples = []
    for spec in corpus.QUERIES:
        signals = capture_signals(hybrid_memory, spec["query"], filters, id_to_key)

        real_hybrid_ms = []
        real_hybrid_ids = None
        for _ in range(LATENCY_REPEATS):
            started = time.perf_counter()
            response = hybrid_memory.search(spec["query"], top_k=TOP_K, filters=filters, explain=True)
            real_hybrid_ms.append((time.perf_counter() - started) * 1000)
            if real_hybrid_ids is None:
                real_hybrid_ids = [item["id"] for item in response["results"]]

        real_vector_ms = []
        real_vector_ids = None
        for _ in range(LATENCY_REPEATS):
            started = time.perf_counter()
            response = vector_only_memory.search(spec["query"], top_k=TOP_K, filters=filters)
            real_vector_ms.append((time.perf_counter() - started) * 1000)
            if real_vector_ids is None:
                real_vector_ids = [item["id"] for item in response["results"]]

        path_checks["total"] += 1
        equal_ids = run_equal_weight(signals)
        if equal_ids == real_hybrid_ids:
            path_checks["equal_weight_matches_real"] += 1
        elif len(mismatch_examples) < 5:
            mismatch_examples.append(
                {
                    "kind": "equal_weight",
                    "key": spec["key"],
                    "replay_top5": [id_to_key.get(i) for i in equal_ids],
                    "real_top5": [id_to_key.get(i) for i in real_hybrid_ids],
                }
            )
        vector_ids = run_vector_only(signals)
        if vector_ids == real_vector_ids:
            path_checks["pure_vector_matches_real"] += 1
        elif len(mismatch_examples) < 5:
            mismatch_examples.append(
                {
                    "kind": "vector_only",
                    "key": spec["key"],
                    "replay_top5": [id_to_key.get(i) for i in vector_ids],
                    "real_top5": [id_to_key.get(i) for i in real_vector_ids],
                }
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
    emit({"probe": "path_check", **path_checks})

    tuning_records = [r for r in records if corpus.TOPIC_SPLIT[r["spec"]["topic"]] == "tuning"]
    holdout_records = [r for r in records if corpus.TOPIC_SPLIT[r["spec"]["topic"]] == "holdout"]

    # tuning：网格选参（只看 tuning 主题）。
    baseline_tuning = evaluate_strategy(tuning_records, "vector_only", run_vector_only)
    equal_tuning = evaluate_strategy(tuning_records, "equal_weight", run_equal_weight)
    equal_recall_by_cat = {c: category_recall(equal_tuning, (c,)) for c in CHINESE_CATEGORIES + IDENTIFIER_CATEGORIES}

    def admits(rows):
        """冻结判据：语义类不低于纯向量，中文类与标识符类不低于纯向量与当前等权。"""
        checks = {}
        for category in SEMANTIC_CATEGORIES:
            checks[f"semantic:{category}"] = category_recall(rows, (category,)) >= category_recall(baseline_tuning, (category,))
        for category in CHINESE_CATEGORIES + IDENTIFIER_CATEGORIES:
            current = category_recall(rows, (category,))
            checks[f"gain:{category}"] = current >= category_recall(baseline_tuning, (category,)) and current >= equal_recall_by_cat[category]
        return all(checks.values()), checks

    weighted_scores = []
    for lam in WEIGHTED_GRID:
        rows = evaluate_strategy(tuning_records, f"weighted:{lam}", lambda s, lam=lam: run_weighted(s, lam))
        ok, checks = admits(rows)
        weighted_scores.append(
            {
                "strategy": "weighted",
                "lambda": lam,
                "admitted": ok,
                "checks": checks,
                "overall": bucket_metrics(rows, with_ci=False),
                "semantic_recall": round(category_recall(rows, SEMANTIC_CATEGORIES), 3),
                "semantic_mrr": round(
                    sum(r["rr"] for r in rows if r["category"] in SEMANTIC_CATEGORIES)
                    / max(1, sum(1 for r in rows if r["category"] in SEMANTIC_CATEGORIES)),
                    3,
                ),
            }
        )
    rrf_scores = []
    for k in RRF_K_GRID:
        for weight in RRF_W_GRID:
            rows = evaluate_strategy(tuning_records, f"rrf:k={k},w={weight}", lambda s, k=k, w=weight: run_rrf(s, k, w))
            ok, checks = admits(rows)
            rrf_scores.append(
                {
                    "strategy": "rrf",
                    "k": k,
                    "weight": weight,
                    "admitted": ok,
                    "checks": checks,
                    "overall": bucket_metrics(rows, with_ci=False),
                    "semantic_recall": round(category_recall(rows, SEMANTIC_CATEGORIES), 3),
                    "semantic_mrr": round(
                        sum(r["rr"] for r in rows if r["category"] in SEMANTIC_CATEGORIES)
                        / max(1, sum(1 for r in rows if r["category"] in SEMANTIC_CATEGORIES)),
                        3,
                    ),
                }
            )

    emit(
        {
            "probe": "tuning",
            "baseline_vector": {
                "overall": bucket_metrics(baseline_tuning, with_ci=False),
                "by_category": {
                    c: bucket_metrics([r for r in baseline_tuning if r["category"] == c], with_ci=False)
                    for c in sorted({r["category"] for r in baseline_tuning})
                },
            },
            "equal_weight": {
                "overall": bucket_metrics(equal_tuning, with_ci=False),
                "by_category": {
                    c: bucket_metrics([r for r in equal_tuning if r["category"] == c], with_ci=False)
                    for c in sorted({r["category"] for r in equal_tuning})
                },
            },
            "weighted_grid": weighted_scores,
            "rrf_grid": rrf_scores,
        }
    )

    def pick(entries, param_keys):
        """每个策略族都产出一个参数点用于检视：优先判据全达标，再按目标排序。

        没有全达标点时退而取达标条数最多、目标最高的点，结果里保留 `admitted=false`，
        判据阈值本身不放宽。
        """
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
        chosen = ranked[0]
        return chosen if chosen["admitted"] else {**chosen, "admitted": False}

    chosen_weighted = pick(weighted_scores, ["lambda"])
    chosen_rrf = pick(rrf_scores, ["k", "weight"])
    emit(
        {
            "probe": "selection",
            "rule": "只看 tuning 主题：优先取判据全达标的点，按达标条数、整体 Recall@5、整体 MRR、语义类 Recall@5、语义类 MRR 排序，同分取参数更小的点（weighted 取更小 λ，rrf 取更小 k 再更小 w）；没有全达标点时也按同序产出一点并在结果里标 admitted=false",
            "weighted": chosen_weighted,
            "rrf": chosen_rrf,
        }
    )

    # 在 tuning 与 holdout 上给四个策略出读数（pairwise 相对纯向量与等权）。
    strategies = [("vector_only", run_vector_only), ("equal_weight", run_equal_weight)]
    if chosen_weighted is not None:
        lam = chosen_weighted["lambda"]
        strategies.append(("weighted", lambda s, lam=lam: run_weighted(s, lam)))
    if chosen_rrf is not None:
        k_value = chosen_rrf["k"]
        w_value = chosen_rrf["weight"]
        strategies.append(("rrf", lambda s, k=k_value, w=w_value: run_rrf(s, k, w)))

    per_query = []
    summaries = {}
    deltas = {}
    changes = {}
    latencies = {}
    for split, split_records in (("tuning", tuning_records), ("holdout", holdout_records)):
        split_rows = {}
        for name, scorer in strategies:
            rows = evaluate_strategy(split_records, name, scorer)
            split_rows[name] = rows
            per_query.extend(
                {
                    "split": split,
                    "key": r["key"],
                    "category": r["category"],
                    "target": r["target"],
                    "strategy": name,
                    "rank": r["rank"],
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
                        c: paired_delta(
                            [r for r in rows if r["category"] == c],
                            [r for r in baseline if r["category"] == c],
                        )
                        for c in sorted({r["category"] for r in rows})
                    },
                },
                "vs_equal_weight": {
                    "overall": paired_delta(rows, equal),
                    "by_category": {
                        c: paired_delta(
                            [r for r in rows if r["category"] == c],
                            [r for r in equal if r["category"] == c],
                        )
                        for c in sorted({r["category"] for r in rows})
                    },
                },
            }
            if name != "vector_only":
                changes.setdefault(split, {})[name] = {
                    "vs_vector_only": rank_changes(rows, baseline),
                    "vs_equal_weight": rank_changes(rows, equal),
                }

    for split in ("tuning", "holdout"):
        emit({"probe": "summary", "split": split, "strategies": summaries[split]})
        emit({"probe": "deltas", "split": split, "strategies": deltas[split]})
        emit({"probe": "rank_changes", "split": split, "strategies": changes[split]})
        emit({"probe": "latency", "split": split, "strategies": latencies[split]})

    # holdout 判据对照（按冻结判据逐条给出通过与否，不降低阈值）。
    verdict = {}
    holdout_rows = {}
    for name, scorer in strategies:
        holdout_rows[name] = evaluate_strategy(holdout_records, name, scorer)
    base_rows = holdout_rows["vector_only"]
    equal_rows = holdout_rows["equal_weight"]
    for name in [n for n, _ in strategies]:
        if name == "vector_only":
            continue
        rows = holdout_rows[name]
        checks = {}
        for category in SEMANTIC_CATEGORIES:
            checks[f"semantic:{category}"] = category_recall(rows, (category,)) >= category_recall(base_rows, (category,))
        for category in CHINESE_CATEGORIES:
            checks[f"chinese_gain:{category}"] = (
                category_recall(rows, (category,)) >= category_recall(base_rows, (category,))
                and category_recall(rows, (category,)) >= category_recall(equal_rows, (category,))
            )
        for category in IDENTIFIER_CATEGORIES:
            checks[f"identifier:{category}"] = (
                category_recall(rows, (category,)) >= category_recall(base_rows, (category,))
                and category_recall(rows, (category,)) >= category_recall(equal_rows, (category,))
            )
        verdict[name] = {"passed": all(checks.values()), "checks": checks}
    emit({"probe": "verdict", "split": "holdout", "criteria": CRITERIA, "strategies": verdict})
    emit({"probe": "per_query", "rows": per_query})
    emit({"probe": "done"})


if __name__ == "__main__":
    main()