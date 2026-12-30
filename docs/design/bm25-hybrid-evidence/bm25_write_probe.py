#!/usr/bin/env python3
"""写入路径实测：新增与更新各自给点写上什么样的 `bm25` 稀疏向量（真实 fastembed 编码器）。

在本地目录 Qdrant 上按存储层的真实入口走三条写路径：
  * `Qdrant.insert`（新增）—— 批量编码，写稠密向量与 `bm25`；
  * `Qdrant.update(vector, payload)`（含向量的全量更新）—— 稀疏向量随文本重算；
  * `Qdrant.update(payload)`（仅 payload）—— 稀疏向量不重算，正文与稀疏向量会不一致。

用法：
    python bm25_write_probe.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
for entry in (str(_REPO_ROOT), str(_HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from bm25_backfill_probe import make_encoder  # noqa: E402

from mem0.vector_stores.qdrant import Qdrant  # noqa: E402

DIMS = 8


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def sparse_state(store, point_id):
    record = store.client.retrieve(
        collection_name=store.collection_name, ids=[point_id], with_payload=True, with_vectors=True
    )[0]
    vectors = record.vector if isinstance(record.vector, dict) else {"": record.vector}
    sparse = vectors.get("bm25")
    return {
        "data": record.payload.get("data"),
        "dense": [round(float(v), 3) for v in vectors.get("", [])],
        "bm25_nnz": None if sparse is None else len(sparse.indices),
        "bm25_indices": None if sparse is None else sorted(int(i) for i in sparse.indices),
    }


def main():
    workdir = tempfile.mkdtemp(prefix="bm25_write_probe_")
    store = Qdrant(collection_name="memories", embedding_model_dims=DIMS, path=os.path.join(workdir, "qdrant"))
    store._bm25_encoder = make_encoder()
    ids = [str(uuid.uuid4()) for _ in range(2)]
    texts = ["配置项 MEM0_DECAY_ENABLED 控制检索衰减开关", "线上容器重启后需要重新挂载数据卷"]

    unit = lambda index: [1.0 if position == index else 0.0 for position in range(DIMS)]  # noqa: E731
    store.insert(vectors=[unit(0), unit(1)], payloads=[{"data": t} for t in texts], ids=ids)
    emit({"probe": "insert", "points": [sparse_state(store, point_id) for point_id in ids]})
    emit({
        "probe": "keyword_search_after_insert",
        "query": "MEM0_DECAY_ENABLED",
        "hits": [hit.payload.get("data") for hit in (store.keyword_search("mem0_decay_enabled", top_k=5) or [])],
    })

    before = sparse_state(store, ids[0])
    store.update(
        ids[0],
        vector=unit(2),
        payload={"data": "配置项 DREAM_ENABLED 控制 Dream 周期任务"},
    )
    emit({"probe": "update_with_vector", "before": before, "after": sparse_state(store, ids[0])})

    payload_before = sparse_state(store, ids[1])
    store.update(ids[1], payload={"data": "解析器遇到未知字段时会保留原始 JSON"})
    emit({"probe": "update_payload_only", "before": payload_before, "after": sparse_state(store, ids[1])})


if __name__ == "__main__":
    main()
