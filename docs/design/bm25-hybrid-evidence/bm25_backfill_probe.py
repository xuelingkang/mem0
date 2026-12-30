#!/usr/bin/env python3
"""存量回填实测：隔离 Qdrant 上逐项核对幂等、续跑与「只补稀疏向量」。

流程（全部在本地目录 Qdrant 上跑，不碰服务端集合）：

  1. 建带 `bm25` 槽位的集合，用 `Qdrant.insert` 写入语料——编码器处于「已试过且不可用」的
     哨兵态，于是点上有稠密向量、没有稀疏向量，与线上存量点的形态一致；
  2. 回填前快照每个点的 ID、稠密向量摘要、payload 摘要，并核对 `keyword_search` 无命中；
  3. 跑 `backfill_bm25`（fastembed 原编码器），再快照一次：ID、稠密向量、payload 必须逐点
     相同，`bm25` 变为非空，`keyword_search` 开始有命中；
  4. 同一集合再跑一次：不产生写入（幂等）；
  5. 另建一份同源集合，用 `--max-points` 分两段跑：第二段从状态文件的游标继续，两段的
     稀疏向量与一次跑完的结果逐点相同（断点续跑）。

用法：
    python bm25_backfill_probe.py --env-file <仓库>/server/.env
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bm25_hybrid_corpus as corpus  # noqa: E402
from fastembed import SparseTextEmbedding  # noqa: E402

from mem0.configs.embeddings.base import BaseEmbedderConfig  # noqa: E402
from mem0.embeddings.openai import OpenAIEmbedding  # noqa: E402
from mem0.utils.lemmatization import lemmatize_for_bm25  # noqa: E402
from mem0.vector_stores.qdrant import Qdrant  # noqa: E402

_backfill_spec = importlib.util.spec_from_file_location("backfill_bm25", _REPO_ROOT / "server" / "backfill_bm25.py")
backfill_module = importlib.util.module_from_spec(_backfill_spec)
sys.modules["backfill_bm25"] = backfill_module
_backfill_spec.loader.exec_module(backfill_module)
backfill_bm25 = backfill_module.backfill_bm25
scan_coverage = backfill_module.scan_coverage

DIMS = 2048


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


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def make_encoder():
    """装配 fastembed 编码器；离线时用只含空 config.json 的本地模型目录。"""
    model_dir = tempfile.mkdtemp(prefix="bm25_model_")
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        handle.write("{}")
    return SparseTextEmbedding(model_name="Qdrant/bm25", specific_model_path=model_dir)


def build_store(path, embedder, collection="memories"):
    """建集合、写语料：走真实写入路径，但编码器是「不可用」哨兵，故不写稀疏向量。"""
    store = Qdrant(collection_name=collection, embedding_model_dims=DIMS, path=path)
    store._bm25_encoder = False  # 哨兵：_get_bm25_encoder() 立即返回 None，等价于编码器不可用
    texts = [doc["data"] for doc in corpus.CORPUS]
    vectors = embedder.embed_batch(texts, "add")
    payloads = [corpus.payload_for(doc) for doc in corpus.CORPUS]
    ids = [as_uuid(doc["key"]) for doc in corpus.CORPUS]
    store.insert(vectors, payloads, ids)
    return store


def as_uuid(key):
    """把语料 key 映射成稳定的 UUID（本地模式要求 UUID 形态的点 ID）。"""
    raw = hashlib.md5(f"bm25-probe:{key}".encode("utf-8")).hexdigest()
    return f"{raw[:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:32]}"


def snapshot(client, collection):
    """逐点快照：ID、稠密向量摘要、payload 摘要、稀疏向量摘要。"""
    ids = sorted(as_uuid(doc["key"]) for doc in corpus.CORPUS)
    records = client.retrieve(collection_name=collection, ids=ids, with_payload=True, with_vectors=True)
    out = {}
    for record in records:
        vectors = record.vector if isinstance(record.vector, dict) else {"": record.vector}
        dense = vectors.get("", [])
        sparse = vectors.get("bm25")
        out[str(record.id)] = {
            "payload": sha(json.dumps(record.payload, sort_keys=True, ensure_ascii=False)),
            "payload_keys": sorted(record.payload.keys()),
            "dense": sha(json.dumps([round(float(v), 6) for v in dense])),
            "bm25": sparse_signature(sparse),
        }
    return out


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sparse_signature(sparse):
    if sparse is None:
        return None
    indices = list(sparse.indices)
    values = [round(float(v), 6) for v in sparse.values]
    if not indices:
        return None
    return sha(json.dumps({"indices": indices, "values": values}))


def keyword_hits(store, query, top_k=5, filters=None):
    hits = store.keyword_search(lemmatize_for_bm25(query), top_k=top_k, filters=filters)
    if hits is None:
        return None
    keys = {as_uuid(doc["key"]): doc["key"] for doc in corpus.CORPUS}
    return [{"key": keys.get(str(hit.id), str(hit.id)), "score": round(hit.score, 4)} for hit in hits]


def main():
    parser = argparse.ArgumentParser(description="BM25 存量回填实测")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / "server" / ".env"))
    parser.add_argument("--workdir", default=None, help="隔离 Qdrant 的落盘目录（默认临时目录）")
    args = parser.parse_args()

    env = load_env(args.env_file) if os.path.exists(args.env_file) else {}
    for key, value in env.items():
        os.environ.setdefault(key, value)
    embedder = OpenAIEmbedding(
        BaseEmbedderConfig(
            model=os.environ.get("MEM0_DEFAULT_EMBEDDER_MODEL", "qwen3-embedding:4b"),
            api_key=os.environ.get("EMBEDDER_API_KEY", "ollama"),
            openai_base_url=os.environ.get("EMBEDDER_BASE_URL", "http://192.168.104.2:11434/v1"),
            embedding_dims=DIMS,
        )
    )
    workdir = args.workdir or tempfile.mkdtemp(prefix="bm25_backfill_probe_")
    emit({"probe": "setup", "workdir": workdir, "docs": len(corpus.CORPUS),
          "tenant_a": sum(1 for d in corpus.CORPUS if d.get("user_id", corpus.TENANT_A) == corpus.TENANT_A)})

    probe_query = "MEM0_DECAY_ENABLED 控制什么"
    fatal = None
    try:
        # —— 场景一：一次跑完 + 幂等 ——
        path = os.path.join(workdir, "full")
        store = build_store(path, embedder)
        encoder = make_encoder()
        store._bm25_encoder = encoder  # 让存储自己的 keyword_search 也走同一个编码器
        scope = {"user_id": corpus.TENANT_A}
        before = snapshot(store.client, store.collection_name)
        emit({"probe": "before_backfill", "coverage": scan_coverage(store.client, store.collection_name),
              "points": len(before), "with_bm25": sum(1 for v in before.values() if v["bm25"]),
              "keyword_hits": keyword_hits(store, probe_query, filters=scope)})

        first = backfill_bm25(store.client, store.collection_name, encoder, batch_size=8)
        after = snapshot(store.client, store.collection_name)
        changed = {
            "ids": sorted(before) != sorted(after),
            "dense": [k for k in before if before[k]["dense"] != after[k]["dense"]],
            "payload": [k for k in before if before[k]["payload"] != after[k]["payload"]],
            "payload_keys": [k for k in before if before[k]["payload_keys"] != after[k]["payload_keys"]],
        }
        emit({"probe": "after_backfill", "stats": first,
              "coverage": scan_coverage(store.client, store.collection_name),
              "with_bm25": sum(1 for v in after.values() if v["bm25"]),
              "changed": changed,
              "keyword_hits": keyword_hits(store, probe_query, filters=scope)})

        second = backfill_bm25(store.client, store.collection_name, encoder, batch_size=8)
        again = snapshot(store.client, store.collection_name)
        emit({"probe": "idempotent_rerun", "stats": second,
              "sparse_identical": all(again[k]["bm25"] == after[k]["bm25"] for k in after)})

        # —— 场景二：分段执行 + 状态文件续跑 ——
        path_resume = os.path.join(workdir, "resume")
        resume_store = build_store(path_resume, embedder)
        state_file = os.path.join(workdir, "state.json")
        part1 = backfill_bm25(resume_store.client, resume_store.collection_name, make_encoder(),
                              batch_size=8, max_points=8, state_path=state_file)
        state = json.load(open(state_file, encoding="utf-8"))
        mid_coverage = scan_coverage(resume_store.client, resume_store.collection_name)
        part2 = backfill_bm25(resume_store.client, resume_store.collection_name, make_encoder(),
                              batch_size=8, state_path=state_file)
        resumed = snapshot(resume_store.client, resume_store.collection_name)
        emit({"probe": "resume", "part1": part1, "state_after_part1": {
            k: state[k] for k in ("version", "offset", "stats") if k in state},
            "coverage_after_part1": mid_coverage, "part2": part2,
            "coverage_final": scan_coverage(resume_store.client, resume_store.collection_name),
            "sparse_matches_full_run": all(resumed[k]["bm25"] == after[k]["bm25"] for k in after)})
    except Exception as exc:  # noqa: BLE001 - 探针要把失败原因原样打出来
        fatal = f"{type(exc).__name__}: {exc}"
        emit({"probe": "fatal", "error": fatal})
    else:
        emit({"probe": "done", "fatal": None})


if __name__ == "__main__":
    main()
