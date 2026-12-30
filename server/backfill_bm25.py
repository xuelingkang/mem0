#!/usr/bin/env python3
"""给存量记忆点补齐 `bm25` 稀疏向量。

写入路径（`Qdrant.insert` / `Qdrant.update`）为新点同时写稠密向量与 `bm25` 稀疏向量；
本仓库的存量点建于该能力上线之前：集合已有 `bm25` 槽位，点上的稀疏向量为空，混合
检索的关键词一路因此拿不到任何候选。本入口只补这一项——按 `payload.text_lemmatized`
（缺省取 `payload.data`，与写入路径同序）经 `prepare_bm25_text` 切分后重算 `bm25`，
把 `bm25_encoding` / `bm25_source_hash` 写进 payload：稠密向量、正文与既有 payload
字段、点 ID 不动，不重新嵌入，也不触碰图谱。

幂等与续跑：稀疏向量非空、编码版本等于当前版本且源文本摘要与当前文本一致的点即
视为已补齐并跳过，重复执行不产生写入；编码版本落后或正文已变的点会被重算。
状态文件记录上一批完成后的 `next_page_offset` 与累计计数，进程中断后以同一
`--state-file` 重跑即从该游标继续。

并发更新保护：写入前按点重读一次，扫描后正文被改写或已被写入路径补齐的点跳过
（计入 `skipped_changed`），不会用旧正文的稀疏向量覆盖并发写入的结果。

在 mem0 容器内执行（读容器 env 的 QDRANT_* / EMBEDDER_EMBEDDING_DIMS）：

    python /app/backfill_bm25.py status
    python /app/backfill_bm25.py run --state-file /app/history/bm25_backfill_state.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

from qdrant_client import QdrantClient, models

from mem0.utils import bm25_tokenization as bm25_text
from mem0.vector_stores.qdrant import Qdrant

logger = logging.getLogger("backfill_bm25")

BM25_VECTOR_NAME = "bm25"
STATE_VERSION = 1
# 与写入路径一致：优先用归一化后的检索文本，缺失才退回原文。
TEXT_FIELDS = ("text_lemmatized", "data")
# scroll / retrieve 要带回的 payload 字段：编码文本 + 编码版本与源文本摘要。
PAYLOAD_FIELDS = (*TEXT_FIELDS, bm25_text.BM25_ENCODING_FIELD, bm25_text.BM25_SOURCE_HASH_FIELD)
_EMPTY_STATS = {
    "scanned": 0,
    "encoded": 0,
    "skipped_existing": 0,
    "skipped_empty_text": 0,
    "skipped_no_tokens": 0,
    "skipped_changed": 0,
    "encode_errors": 0,
    "batches": 0,
    "writes": 0,
}


def text_for_bm25(payload: Optional[Dict[str, Any]]) -> str:
    """取一个点要编码的文本，顺序与 `Qdrant.insert` 相同。"""
    payload = payload or {}
    for field in TEXT_FIELDS:
        value = payload.get(field)
        if value:
            return value
    return ""


def has_sparse_vector(vectors: Any) -> bool:
    """判断点上的 `bm25` 稀疏向量是否非空。

    `scroll(with_vectors=["bm25"])` 对没有该命名向量的点返回空字典，对写入后又被清空的点
    返回空 `indices`：两种都算缺失，交回填补齐。
    """
    if not isinstance(vectors, dict):
        return False
    sparse = vectors.get(BM25_VECTOR_NAME)
    if sparse is None:
        return False
    indices = sparse.get("indices") if isinstance(sparse, dict) else getattr(sparse, "indices", None)
    return bool(indices)


def point_is_current(payload: Optional[Dict[str, Any]], vectors: Any) -> bool:
    """判断一个点的稀疏向量是否已按当前编码规则写好。

    三项同时成立才算已补齐：`bm25` 非空、payload 的编码版本等于当前版本、
    源文本摘要等于当前编码文本的 md5。版本落后（旧分词规则写出）或正文已变
    （payload 改了而稀疏向量没重算）的点都返回 False，交回填重算。
    """
    payload = payload or {}
    if payload.get(bm25_text.BM25_ENCODING_FIELD) != bm25_text.BM25_ENCODING_VERSION:
        return False
    text = text_for_bm25(payload)
    if not text:
        return False
    if payload.get(bm25_text.BM25_SOURCE_HASH_FIELD) != bm25_text.source_hash(text):
        return False
    return has_sparse_vector(vectors)


def _to_sparse_vector(encoded: Any) -> Optional[models.SparseVector]:
    """把编码器输出（fastembed 的 SparseEmbedding）转成请求体里的 SparseVector。"""
    if encoded is None:
        return None
    indices = getattr(encoded, "indices", None) if not isinstance(encoded, dict) else encoded.get("indices")
    values = getattr(encoded, "values", None) if not isinstance(encoded, dict) else encoded.get("values")
    # 编码器给的是 numpy 数组（也可能是 list）：用长度判定，不能对数组取布尔值。
    if values is None or indices is None or len(indices) == 0:
        return None
    return models.SparseVector(
        indices=[int(i) for i in indices],
        values=[float(v) for v in values],
    )


def _encode_batch(encoder: Any, texts: List[str], stats: Dict[str, int]) -> List[Optional[models.SparseVector]]:
    """批量编码一批文本；整批失败时退回逐条，单条失败只失败该条。

    返回与 `texts` 等长的列表，元素为 None 表示该文本没有可哈希的 token（分词后为空，
    计入 `skipped_no_tokens`）或该条编码抛错（计入 `encode_errors`）——两者都不写，
    也不终止整轮回填。
    """
    try:
        encoded = list(encoder.embed([bm25_text.prepare_bm25_text(text) for text in texts]))
        if len(encoded) != len(texts):
            raise ValueError(f"batch returned {len(encoded)} vectors for {len(texts)} texts")
        vectors: List[Optional[models.SparseVector]] = []
        for item in encoded:
            sparse = _to_sparse_vector(item)
            if sparse is None:
                stats["skipped_no_tokens"] += 1
            vectors.append(sparse)
        return vectors
    except Exception as exc:  # noqa: BLE001 - 单批失败不得终止整轮回填
        logger.debug("BM25 batch encoding failed (%s); falling back to per-text encoding", exc)
    vectors = []
    for text in texts:
        try:
            single = list(encoder.embed([bm25_text.prepare_bm25_text(text)]))
            sparse = _to_sparse_vector(single[0]) if single else None
            if sparse is None:
                stats["skipped_no_tokens"] += 1
            vectors.append(sparse)
        except Exception as exc:  # noqa: BLE001 - 见上
            logger.warning("BM25 encoding failed for one point: %s", exc)
            stats["encode_errors"] += 1
            vectors.append(None)
    return vectors


def scan_coverage(client: QdrantClient, collection_name: str, batch_size: int = 512) -> Dict[str, int]:
    """清点集合里 `bm25` 稀疏向量的覆盖情况。

    Returns:
        `{"points", "with_bm25", "current", "stale", "missing", "without_text"}`：
        `current` 是按当前编码规则写好的点数，`stale` 是稀疏向量非空但编码版本落后
        或源文本摘要不符的点数，`missing` 是 `points - current`（回填要处理的点），
        `without_text` 是既没有 `text_lemmatized` 也没有 `data` 的点数（计入 `missing`）。
    """
    total = with_bm25 = current = without_text = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=list(PAYLOAD_FIELDS),
            with_vectors=[BM25_VECTOR_NAME],
        )
        if not points:
            break
        for point in points:
            total += 1
            if has_sparse_vector(point.vector):
                with_bm25 += 1
            if point_is_current(point.payload, point.vector):
                current += 1
            elif not text_for_bm25(point.payload):
                without_text += 1
        if offset is None:
            break
    return {
        "points": total,
        "with_bm25": with_bm25,
        "current": current,
        "stale": with_bm25 - current,
        "missing": total - current,
        "without_text": without_text,
    }


def _load_state(state_path: Optional[str]) -> Dict[str, Any]:
    """读状态文件；不存在或损坏时按「从头开始」处理。"""
    if not state_path or not os.path.exists(state_path):
        return {}
    try:
        with open(state_path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("State file %s unreadable (%s); starting from the beginning", state_path, exc)
        return {}
    if not isinstance(state, dict) or state.get("version") != STATE_VERSION:
        return {}
    return state


def _save_state(state_path: str, state: Dict[str, Any]) -> None:
    """原子落盘状态文件（先写临时文件再改名），避免中断留下半截 JSON。"""
    tmp_path = f"{state_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, sort_keys=True)
    os.replace(tmp_path, state_path)


def backfill_bm25(
    client: QdrantClient,
    collection_name: str,
    encoder: Any,
    *,
    batch_size: int = 256,
    max_points: Optional[int] = None,
    state_path: Optional[str] = None,
    dry_run: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """为集合里缺 `bm25` 稀疏向量的点补齐该向量。

    只写 `bm25` 命名向量（`update_vectors`），稠密向量与 payload 不参与写入。

    Args:
        client: Qdrant 客户端（本地目录或服务端）。
        collection_name: 目标集合名；必须已带 `bm25` 稀疏槽位。
        encoder: 稀疏编码器，暴露 `embed(list[str])` 返回可迭代的 `SparseEmbedding`。
        batch_size: 每次 scroll 与写入的点数。
        max_points: 本轮最多扫描的点数（分段执行用）；None 表示跑完全集。
        state_path: 状态文件路径；给出时每批写入后落盘游标与计数。
        dry_run: 只清点、不写入、不写状态。
        progress: 进度回调，默认不输出。

    Returns:
        统计字典，含 `scanned` / `encoded` / `skipped_existing` / `skipped_empty_text` /
        `skipped_no_tokens` / `skipped_changed` / `encode_errors` / `batches` / `writes`
        与游标 `offset`。
    """
    state = _load_state(state_path)
    stats = dict(_EMPTY_STATS)
    offset = state.get("offset")
    if offset is not None:
        stats["resumed"] = 1
    emit = progress or (lambda _message: None)

    while True:
        if max_points is not None and stats["scanned"] >= max_points:
            break
        limit = batch_size if max_points is None else min(batch_size, max_points - stats["scanned"])
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=limit,
            offset=offset,
            with_payload=list(PAYLOAD_FIELDS),
            with_vectors=[BM25_VECTOR_NAME],
        )
        if not points:
            offset = None
            break

        stats["scanned"] += len(points)
        encode_ids: List[Any] = []
        encode_texts: List[str] = []
        for point in points:
            if point_is_current(point.payload, point.vector):
                stats["skipped_existing"] += 1
                continue
            text = text_for_bm25(point.payload)
            if not text:
                stats["skipped_empty_text"] += 1
                continue
            encode_ids.append(point.id)
            encode_texts.append(text)

        if encode_texts:
            vectors = _encode_batch(encoder, encode_texts, stats)
            if dry_run:
                stats["encoded"] += sum(1 for sparse in vectors if sparse is not None)
            else:
                written, changed = _write_backfilled(
                    client, collection_name, encode_ids, encode_texts, vectors
                )
                stats["skipped_changed"] += changed
                if written:
                    stats["writes"] += 1
                stats["encoded"] += written

        stats["batches"] += 1
        offset = next_offset
        if state_path and not dry_run:
            _save_state(state_path, {"version": STATE_VERSION, "offset": offset, "stats": stats})
        emit(
            f"scanned={stats['scanned']} encoded={stats['encoded']} "
            f"existing={stats['skipped_existing']} no_tokens={stats['skipped_no_tokens']} "
            f"changed={stats['skipped_changed']}"
        )
        if next_offset is None:
            break

    stats["offset"] = offset
    return stats


def _write_backfilled(
    client: QdrantClient,
    collection_name: str,
    ids: List[Any],
    texts: List[str],
    vectors: List[Optional[models.SparseVector]],
) -> tuple[int, int]:
    """写回一批稀疏向量与编码字段，写入前逐点重读以避开并发更新。

    扫描之后正文被改写、点已被删或已被写入路径按当前规则补齐的条目整条跳过，
    不用旧正文的稀疏向量覆盖并发写入的结果。写入在一个 `batch_update_points`
    请求里同时更新 `bm25` 向量与编码字段。

    Returns:
        `(写入点数, 跳过的变化点数)`。
    """
    candidates = [(pid, text, sparse) for pid, text, sparse in zip(ids, texts, vectors) if sparse is not None]
    if not candidates:
        return 0, 0
    records = client.retrieve(
        collection_name=collection_name,
        ids=[pid for pid, _, _ in candidates],
        with_payload=list(PAYLOAD_FIELDS),
        with_vectors=[BM25_VECTOR_NAME],
    )
    by_id = {str(record.id): record for record in records}
    vector_updates: List[models.PointVectors] = []
    operations: List[Any] = []
    changed = 0
    for point_id, text, sparse in candidates:
        record = by_id.get(str(point_id))
        if (
            record is None
            or point_is_current(record.payload, record.vector)
            or text_for_bm25(record.payload) != text
        ):
            changed += 1
            continue
        vector_updates.append(models.PointVectors(id=point_id, vector={BM25_VECTOR_NAME: sparse}))
        operations.append(
            models.SetPayloadOperation(
                set_payload=models.SetPayload(
                    payload={
                        bm25_text.BM25_ENCODING_FIELD: bm25_text.BM25_ENCODING_VERSION,
                        bm25_text.BM25_SOURCE_HASH_FIELD: bm25_text.source_hash(text),
                    },
                    points=[point_id],
                )
            )
        )
    if not vector_updates:
        return 0, changed
    client.batch_update_points(
        collection_name=collection_name,
        update_operations=[models.UpdateVectorsOperation(update_vectors=models.UpdateVectors(points=vector_updates))]
        + operations,
    )
    return len(vector_updates), changed


def require_bm25_store(
    collection_name: str,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    path: Optional[str] = None,
    dims: int = 2048,
) -> Qdrant:
    """连上集合并确认 `bm25` 稀疏槽位存在，返回装配好的 `Qdrant` 存储。

    复用存储自身的槽位判定与编码器装配：集合名拼错时不会新建空集合，
    没有 `bm25` 槽位的旧集合（建库早于混合检索）直接拒绝，不做半套回填。
    """
    client = QdrantClient(path=path) if path else QdrantClient(host=host, port=port)
    if not client.collection_exists(collection_name):
        raise LookupError(f"collection '{collection_name}' does not exist")
    store = Qdrant(collection_name=collection_name, embedding_model_dims=dims, client=client)
    if not store._has_bm25_slot:
        raise ValueError(
            f"collection '{collection_name}' has no '{BM25_VECTOR_NAME}' sparse vector slot; "
            "BM25 backfill needs a collection created with hybrid search support"
        )
    return store


def _format_counts(payload: Dict[str, Any]) -> str:
    parts = [f"{key}={value}" for key, value in payload.items() if key != "offset"]
    return " ".join(parts)


def main(argv: Optional[Iterable[str]] = None) -> int:
    """命令行入口：`status` 清点覆盖，`run` 补写稀疏向量。"""
    parser = argparse.ArgumentParser(description="给存量记忆点补齐 bm25 稀疏向量")
    parser.add_argument("command", choices=("run", "status"))
    parser.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION_NAME", "memories"))
    parser.add_argument("--host", default=os.environ.get("QDRANT_HOST", "qdrant"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("QDRANT_PORT", "6333")))
    parser.add_argument("--path", default=None, help="本地 Qdrant 目录（不走网络）")
    parser.add_argument("--dims", type=int, default=int(os.environ.get("EMBEDDER_EMBEDDING_DIMS", "2048")))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-points", type=int, default=None, help="本轮最多扫描的点数（分段执行用）")
    parser.add_argument(
        "--state-file",
        default=os.environ.get("BM25_BACKFILL_STATE", "/tmp/bm25_backfill_state.json"),
    )
    parser.add_argument("--dry-run", action="store_true", help="只清点、不写入")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        store = require_bm25_store(
            args.collection, host=args.host, port=args.port, path=args.path, dims=args.dims
        )
    except (LookupError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    client = store.client
    if args.command == "status":
        counts = scan_coverage(client, args.collection)
        print(_format_counts(counts), flush=True)
        return 0

    encoder = store._get_bm25_encoder()
    if encoder is None:
        print(
            "error: BM25 encoder unavailable (fastembed installed with the Qdrant/bm25 model cached, "
            "and jieba installed for Chinese segmentation)",
            file=sys.stderr,
        )
        return 2

    started = time.perf_counter()
    result = backfill_bm25(
        client,
        args.collection,
        encoder,
        batch_size=args.batch_size,
        max_points=args.max_points,
        state_path=args.state_file,
        dry_run=args.dry_run,
        progress=lambda message: print(message, flush=True),
    )
    elapsed = time.perf_counter() - started
    print(f"done {_format_counts(result)} elapsed={elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
