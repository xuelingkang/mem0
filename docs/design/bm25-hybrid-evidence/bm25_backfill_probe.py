#!/usr/bin/env python3
"""存量回填实测：隔离 Qdrant 上逐项核对幂等、续跑、版本升级、并发保护与「只补稀疏向量」。

流程（全部在本地目录 Qdrant 上跑，不碰服务端集合）：

  1. 建带 `bm25` 槽位的集合，用 `Qdrant.insert` 写入语料——编码器处于「已试过且不可用」的
     哨兵态，于是点上有稠密向量、没有稀疏向量，与线上存量点的形态一致；
  2. 回填前快照每个点的 ID、稠密向量摘要、既有 payload 摘要与编码字段，并核对中文局部查询的
     `keyword_search` 无命中；
  3. 跑 `backfill_bm25`（当前编码规则：jieba 切分中文，编码版本 2），再快照一次：ID、稠密向量、
     既有 payload 字段逐点相同，`bm25` 变为非空，点带上 `bm25_encoding` / `bm25_source_hash`，
     `keyword_search` 开始命中；相同集合再跑一次不产生写入（幂等）；
  4. 另建一份同源集合，用 `--max-points` 分两段跑：第二段从状态文件的游标继续，两段的
     稀疏向量与一次跑完的结果逐点相同（断点续跑）；
  5. 旧编码版本（版本 1、未切分中文）写出的点被重算，版本与源文本摘要更新为当前规则；
  6. 扫描后、写入前被并发改写（写入路径已按当前规则补齐）的点被跳过，计入 `skipped_changed`，
     不会被旧正文的稀疏向量覆盖。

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
import time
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
from mem0.utils import bm25_tokenization as bm25_text  # noqa: E402
from mem0.utils.lemmatization import lemmatize_for_bm25  # noqa: E402
from mem0.vector_stores.qdrant import Qdrant  # noqa: E402

_backfill_spec = importlib.util.spec_from_file_location("backfill_bm25", _REPO_ROOT / "server" / "backfill_bm25.py")
backfill_module = importlib.util.module_from_spec(_backfill_spec)
sys.modules["backfill_bm25"] = backfill_module
_backfill_spec.loader.exec_module(backfill_module)
backfill_bm25 = backfill_module.backfill_bm25
scan_coverage = backfill_module.scan_coverage

DIMS = 2048
META_KEYS = (bm25_text.BM25_ENCODING_FIELD, bm25_text.BM25_SOURCE_HASH_FIELD)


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
    """逐点快照：ID、稠密向量摘要、既有 payload 摘要、编码字段与稀疏向量摘要。"""
    ids = sorted(as_uuid(doc["key"]) for doc in corpus.CORPUS)
    records = client.retrieve(collection_name=collection, ids=ids, with_payload=True, with_vectors=True)
    out = {}
    for record in records:
        vectors = record.vector if isinstance(record.vector, dict) else {"": record.vector}
        dense = vectors.get("", [])
        sparse = vectors.get("bm25")
        payload = dict(record.payload or {})
        meta = {key: payload.pop(key, None) for key in META_KEYS}
        out[str(record.id)] = {
            "payload": sha(json.dumps(payload, sort_keys=True, ensure_ascii=False)),
            "payload_keys": sorted(payload.keys()),
            "dense": sha(json.dumps([round(float(v), 6) for v in dense])),
            "bm25": sparse_signature(sparse),
            "meta": meta,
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
    emit(
        {
            "probe": "setup",
            "workdir": workdir,
            "docs": len(corpus.CORPUS),
            "encoding_version": bm25_text.BM25_ENCODING_VERSION,
        }
    )

    probe_query = "重新挂载数据卷"
    fatal = None
    try:
        # —— 场景一：一次跑完 + 幂等 ——
        path = os.path.join(workdir, "full")
        store = build_store(path, embedder)
        encoder = make_encoder()
        store._bm25_encoder = encoder  # 让存储自己的 keyword_search 也走同一个编码器
        scope = {"user_id": corpus.TENANT_A}
        before = snapshot(store.client, store.collection_name)
        emit(
            {
                "probe": "before_backfill",
                "coverage": scan_coverage(store.client, store.collection_name),
                "points": len(before),
                "with_bm25": sum(1 for v in before.values() if v["bm25"]),
                "keyword_hits": keyword_hits(store, probe_query, filters=scope),
            }
        )

        started = time.perf_counter()
        first = backfill_bm25(store.client, store.collection_name, encoder, batch_size=8)
        first_elapsed = round(time.perf_counter() - started, 2)
        after = snapshot(store.client, store.collection_name)
        changed = {
            "ids": sorted(before) != sorted(after),
            "dense": [k for k in before if before[k]["dense"] != after[k]["dense"]],
            "payload": [k for k in before if before[k]["payload"] != after[k]["payload"]],
            "payload_keys": [k for k in before if before[k]["payload_keys"] != after[k]["payload_keys"]],
        }
        meta_bad = [
            k
            for k in after
            if after[k]["meta"][bm25_text.BM25_ENCODING_FIELD] != bm25_text.BM25_ENCODING_VERSION
            or after[k]["meta"][bm25_text.BM25_SOURCE_HASH_FIELD]
            != bm25_text.source_hash(corpus.payload_for(corpus.doc_by_key(_key_of(k)))["text_lemmatized"])
        ]
        emit(
            {
                "probe": "after_backfill",
                "elapsed_s": first_elapsed,
                "stats": first,
                "coverage": scan_coverage(store.client, store.collection_name),
                "with_bm25": sum(1 for v in after.values() if v["bm25"]),
                "changed": changed,
                "meta_bad": meta_bad,
                "keyword_hits": keyword_hits(store, probe_query, filters=scope),
            }
        )

        second = backfill_bm25(store.client, store.collection_name, encoder, batch_size=8)
        again = snapshot(store.client, store.collection_name)
        emit(
            {
                "probe": "idempotent_rerun",
                "stats": second,
                "sparse_identical": all(again[k]["bm25"] == after[k]["bm25"] for k in after),
                "meta_identical": all(again[k]["meta"] == after[k]["meta"] for k in after),
            }
        )

        # —— 场景二：分段执行 + 状态文件续跑 ——
        path_resume = os.path.join(workdir, "resume")
        resume_store = build_store(path_resume, embedder)
        state_file = os.path.join(workdir, "state.json")
        part1 = backfill_bm25(
            resume_store.client, resume_store.collection_name, make_encoder(), batch_size=8, max_points=8, state_path=state_file
        )
        state = json.load(open(state_file, encoding="utf-8"))
        mid_coverage = scan_coverage(resume_store.client, resume_store.collection_name)
        part2 = backfill_bm25(
            resume_store.client, resume_store.collection_name, make_encoder(), batch_size=8, state_path=state_file
        )
        resumed = snapshot(resume_store.client, resume_store.collection_name)
        emit(
            {
                "probe": "resume",
                "part1": part1,
                "state_after_part1": {k: state[k] for k in ("version", "offset", "stats") if k in state},
                "coverage_after_part1": mid_coverage,
                "part2": part2,
                "coverage_final": scan_coverage(resume_store.client, resume_store.collection_name),
                "sparse_matches_full_run": all(resumed[k]["bm25"] == after[k]["bm25"] for k in after),
            }
        )

        # —— 场景三：旧编码版本写出的点被重算 ——
        path_stale = os.path.join(workdir, "stale")
        stale_store = build_store(path_stale, embedder)
        stale_store._bm25_encoder = make_encoder()
        stale_id = as_uuid("zh_deploy")
        stale_text = corpus.doc_by_key("zh_deploy")["data"]
        legacy_encoder = make_encoder()
        legacy_vector = list(legacy_encoder.embed([stale_text]))[0]  # 旧规则：原样编码，不切分中文
        from qdrant_client.models import PointVectors, SparseVector

        stale_store.client.update_vectors(
            collection_name=stale_store.collection_name,
            points=[PointVectors(id=stale_id, vector={"bm25": SparseVector(
                indices=[int(i) for i in legacy_vector.indices], values=[float(v) for v in legacy_vector.values]
            )})],
        )
        stale_store.client.set_payload(
            collection_name=stale_store.collection_name,
            payload={
                bm25_text.BM25_ENCODING_FIELD: bm25_text.BM25_ENCODING_VERSION - 1,
                bm25_text.BM25_SOURCE_HASH_FIELD: bm25_text.source_hash(stale_text),
            },
            points=[stale_id],
        )
        legacy_state = snapshot(stale_store.client, stale_store.collection_name)[stale_id]
        stale_result = backfill_bm25(stale_store.client, stale_store.collection_name, make_encoder(), batch_size=8)
        migrated_state = snapshot(stale_store.client, stale_store.collection_name)[stale_id]
        emit(
            {
                "probe": "stale_version_reencode",
                "stats": stale_result,
                "before": legacy_state,
                "after": migrated_state,
                "bm25_changed": legacy_state["bm25"] != migrated_state["bm25"],
                "payload_unchanged": legacy_state["payload"] == migrated_state["payload"],
                "dense_unchanged": legacy_state["dense"] == migrated_state["dense"],
                "coverage": scan_coverage(stale_store.client, stale_store.collection_name),
            }
        )

        # —— 场景四：扫描后、写入前的并发更新保护 ——
        path_race = os.path.join(workdir, "race")
        race_store = build_store(path_race, embedder)
        race_encoder = make_encoder()
        race_store._bm25_encoder = race_encoder
        race_id = as_uuid("zh_deploy")
        new_text = "并发更新后的正文：容器重启后要重新挂载证书卷。"
        real_embed = race_encoder.embed
        fired = {"done": False}

        def racing_embed(texts):
            if not fired["done"]:
                fired["done"] = True
                race_store.update(
                    vector_id=race_id,
                    vector=embedder.embed(new_text, "update"),
                    payload={"data": new_text, "text_lemmatized": lemmatize_for_bm25(new_text), "user_id": corpus.TENANT_A},
                )
            return real_embed(texts)

        race_encoder.embed = racing_embed
        # 单批装下全部点：并发更新落在「扫描后、写回前」的窗口里，检验写入前重读的守卫
        race_result = backfill_bm25(race_store.client, race_store.collection_name, race_encoder, batch_size=128)
        race_state = snapshot(race_store.client, race_store.collection_name)[race_id]
        race_record = race_store.client.retrieve(
            collection_name=race_store.collection_name, ids=[race_id], with_payload=True
        )[0]
        emit(
            {
                "probe": "concurrent_update_guard",
                "stats": race_result,
                "point_text": race_record.payload.get("data"),
                "point_meta": race_state["meta"],
                "meta_matches_concurrent_text": race_state["meta"][bm25_text.BM25_SOURCE_HASH_FIELD]
                == bm25_text.source_hash(new_text),
                "concurrent_write_preserved": race_record.payload.get("data") == new_text,
            }
        )
    except Exception as exc:  # noqa: BLE001 - 探针要把失败原因原样打出来
        fatal = f"{type(exc).__name__}: {exc}"
        emit({"probe": "fatal", "error": fatal})
    else:
        emit({"probe": "done", "fatal": None})


def _key_of(point_id):
    for doc in corpus.CORPUS:
        if as_uuid(doc["key"]) == point_id:
            return doc["key"]
    raise KeyError(point_id)


if __name__ == "__main__":
    main()
