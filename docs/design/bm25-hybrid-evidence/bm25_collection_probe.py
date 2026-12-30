#!/usr/bin/env python3
"""集合侧只读清点：`bm25` 槽位配置与稀疏向量覆盖（不写库）。

默认读环境变量 `QDRANT_HOST` / `QDRANT_PORT` / `QDRANT_COLLECTION_NAME`，只发读请求：
集合配置、点数、已带非空 `bm25` 的点数、缺检索文本的点数。输出只有计数与配置，不含 payload。

用法：
    python bm25_collection_probe.py --host <qdrant> --port 6333 --collection memories_qwen3_4b
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_spec = importlib.util.spec_from_file_location("backfill_bm25", _REPO_ROOT / "server" / "backfill_bm25.py")
backfill_module = importlib.util.module_from_spec(_spec)
sys.modules["backfill_bm25"] = backfill_module
_spec.loader.exec_module(backfill_module)


def main():
    parser = argparse.ArgumentParser(description="只读清点集合的 bm25 稀疏向量覆盖")
    parser.add_argument("--host", default=os.environ.get("QDRANT_HOST", "qdrant"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("QDRANT_PORT", "6333")))
    parser.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION_NAME", "memories"))
    parser.add_argument("--path", default=None, help="本地 Qdrant 目录（不走网络）")
    args = parser.parse_args()

    client = QdrantClient(path=args.path) if args.path else QdrantClient(host=args.host, port=args.port)
    info = client.get_collection(args.collection)
    params = info.config.params
    print(
        json.dumps(
            {
                "probe": "collection",
                "collection": args.collection,
                "points": info.points_count,
                "dense": {
                    "size": getattr(params.vectors, "size", None),
                    "distance": str(getattr(params.vectors, "distance", None)),
                },
                "sparse_vectors": {
                    name: {"modifier": str(config.modifier)}
                    for name, config in (params.sparse_vectors or {}).items()
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    print(
        json.dumps(
            {"probe": "coverage", **backfill_module.scan_coverage(client, args.collection)},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
