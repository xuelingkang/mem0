"""Tests for the BM25 sparse-vector backfill (`server/backfill_bm25.py`).

设计见 `docs/design/bm25-hybrid.md`。这里钉的是**回填自身的语义**，不重复验证 fastembed
的分词行为（那是实测面的职责）：

  * 只写 `bm25` 命名向量：点的 ID、稠密向量与 payload 在回填前后逐字节不变；
  * 幂等：已有非空 `bm25` 的点跳过，第二次执行不产生任何写入；
  * 断点续跑：状态文件里的游标让中断后的执行从下一批继续，且不重写已补齐的点；
  * 边界：没有检索文本的点跳过、分词后为空（无 token）的点跳过、`dry-run` 不写库；
  * 入口守卫：集合不存在或没有 `bm25` 槽位时拒绝执行，且不新建集合。

被测模块按文件路径导入（`server/` 不是 Python 包）；外部依赖只替换编码器与 Qdrant
客户端，不重写被测逻辑。
"""

import hashlib
import importlib.util
import json
import sys
import uuid
from pathlib import Path

import pytest
from qdrant_client.models import Distance, PointStruct, VectorParams

from mem0.vector_stores.qdrant import Qdrant

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKFILL_PATH = _REPO_ROOT / "server" / "backfill_bm25.py"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_spec = importlib.util.spec_from_file_location("bm25_backfill", _BACKFILL_PATH)
backfill = importlib.util.module_from_spec(_spec)
sys.modules["bm25_backfill"] = backfill
_spec.loader.exec_module(backfill)

DIMS = 4


class _Sparse:
    """fastembed SparseEmbedding 的形状：indices / values 两个序列。"""

    def __init__(self, indices, values):
        self.indices = indices
        self.values = values


class _Encoder:
    """确定性编码器：token id 由文本长度与首字符决定，便于逐点核对写入了什么。"""

    def __init__(self, empty_for=()):
        self.empty_for = set(empty_for)
        self.batch_calls = 0
        self.single_calls = 0
        self.texts = []
        self.fail_texts = set()

    def _encode(self, text):
        if text in self.fail_texts:
            raise RuntimeError("encoder exploded")
        if text in self.empty_for:
            return _Sparse([], [])
        return _Sparse([len(text), ord(text[0]) % 997], [0.5, 0.25])

    def embed(self, texts):
        texts = list(texts)
        if len(texts) > 1:
            self.batch_calls += 1
            self.texts.extend(texts)
            return [self._encode(text) for text in texts]
        self.single_calls += 1
        self.texts.extend(texts)
        return [self._encode(text) for text in texts]


def _dense(seed):
    return [float((seed + i) % 7) / 7.0 + 0.1 for i in range(DIMS)]


@pytest.fixture()
def store(tmp_path):
    return Qdrant(collection_name="memories", embedding_model_dims=DIMS, path=str(tmp_path / "qdrant"))


def _seed(store, rows):
    """按「存量点」的形态写点：只有稠密向量，没有 `bm25` 稀疏向量。"""
    points = [
        PointStruct(id=str(uuid.uuid4()), vector={"": _dense(index)}, payload=payload)
        for index, payload in enumerate(rows)
    ]
    store.client.upsert(collection_name=store.collection_name, points=points)
    return [point.id for point in points]


def _snapshot(store, ids):
    """取一组点的 ID、稠密向量摘要与 payload 摘要，用于核对回填不动这些内容。"""
    records = store.client.retrieve(
        collection_name=store.collection_name, ids=ids, with_payload=True, with_vectors=True
    )
    snapshot = {}
    for record in records:
        dense = record.vector.get("", []) if isinstance(record.vector, dict) else record.vector
        snapshot[str(record.id)] = {
            "dense": hashlib.sha256(json.dumps([round(float(v), 6) for v in dense]).encode()).hexdigest(),
            "payload": hashlib.sha256(
                json.dumps(record.payload, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
            "payload_keys": sorted(record.payload.keys()),
        }
    return snapshot


def _bm25_indices(store, point_id):
    record = store.client.retrieve(
        collection_name=store.collection_name, ids=[point_id], with_vectors=["bm25"]
    )[0]
    sparse = record.vector.get("bm25")
    return None if sparse is None else list(sparse.indices)


def _rows(count=5):
    return [
        {
            "data": f"第 {i} 条记忆正文 mem0_graph_enabled",
            "text_lemmatized": f"第 {i} 条记忆正文 mem0_graph_enabled",
            "user_id": "u1",
            "created_at": f"2026-01-0{i + 1}T00:00:00+00:00",
            "hash": f"h{i}",
        }
        for i in range(count)
    ]


def test_backfill_fills_missing_vectors_and_preserves_points(store):
    ids = _seed(store, _rows())
    before = _snapshot(store, ids)
    encoder = _Encoder()

    result = backfill.backfill_bm25(store.client, store.collection_name, encoder, batch_size=2)

    assert result["scanned"] == len(ids)
    assert result["encoded"] == len(ids)
    assert result["writes"] == 3  # 5 点按 batch_size=2 分三批
    assert result["skipped_existing"] == 0
    assert _snapshot(store, ids) == before
    for point_id in ids:
        assert _bm25_indices(store, point_id) is not None
    assert backfill.scan_coverage(store.client, store.collection_name) == {
        "points": len(ids),
        "with_bm25": len(ids),
        "missing": 0,
        "without_text": 0,
    }


def test_backfill_is_idempotent(store):
    ids = _seed(store, _rows())
    backfill.backfill_bm25(store.client, store.collection_name, _Encoder(), batch_size=2)
    after_first = _snapshot(store, ids)
    encoder = _Encoder()

    second = backfill.backfill_bm25(store.client, store.collection_name, encoder, batch_size=2)

    assert second["scanned"] == len(ids)
    assert second["encoded"] == 0
    assert second["writes"] == 0
    assert second["skipped_existing"] == len(ids)
    assert encoder.texts == []
    assert _snapshot(store, ids) == after_first


def test_backfill_resumes_from_state_file(store, tmp_path):
    ids = _seed(store, _rows(6))
    state_file = str(tmp_path / "state.json")
    encoder = _Encoder()

    first = backfill.backfill_bm25(
        store.client, store.collection_name, encoder, batch_size=2, max_points=2, state_path=state_file
    )

    assert first["scanned"] == 2
    assert first["encoded"] == 2
    saved = json.loads(Path(state_file).read_text())
    assert saved["offset"] is not None
    assert backfill.scan_coverage(store.client, store.collection_name)["with_bm25"] == 2

    second = backfill.backfill_bm25(
        store.client, store.collection_name, _Encoder(), batch_size=2, state_path=state_file
    )

    assert second["scanned"] == len(ids) - 2
    assert second["skipped_existing"] == 0
    assert second["encoded"] == len(ids) - 2
    assert backfill.scan_coverage(store.client, store.collection_name)["with_bm25"] == len(ids)
    assert len(encoder.texts) == 2


def test_backfill_skips_points_without_text(store):
    rows = [
        {"data": "有正文的点", "text_lemmatized": "有正文的点"},
        {"user_id": "u1", "created_at": "2026-01-01T00:00:00+00:00"},
        {"text_lemmatized": "只有归一化文本"},
    ]
    ids = _seed(store, rows)
    encoder = _Encoder()

    result = backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert result["encoded"] == 2
    assert result["skipped_empty_text"] == 1
    assert sorted(encoder.texts) == sorted(["有正文的点", "只有归一化文本"])
    assert _bm25_indices(store, ids[1]) is None
    coverage = backfill.scan_coverage(store.client, store.collection_name)
    assert coverage == {"points": 3, "with_bm25": 2, "missing": 1, "without_text": 1}


def test_backfill_skips_text_without_tokens_and_isolates_encoder_errors(store):
    rows = [
        {"data": "《》——"},
        {"data": "正常文本"},
        {"data": "编码器会抛错的文本"},
    ]
    ids = _seed(store, rows)
    encoder = _Encoder(empty_for={"《》——"})
    encoder.fail_texts = {"编码器会抛错的文本"}

    result = backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert result["encoded"] == 1
    assert result["skipped_no_tokens"] == 1
    assert result["encode_errors"] == 1
    assert _bm25_indices(store, ids[1]) is not None
    assert _bm25_indices(store, ids[0]) is None
    assert _bm25_indices(store, ids[2]) is None


def test_backfill_counts_encoder_exceptions_per_text(store):
    rows = [{"data": "第一条"}, {"data": "第二条"}, {"data": "第三条"}]
    ids = _seed(store, rows)
    encoder = _Encoder()
    encoder.fail_texts = {"第二条"}

    result = backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert result["encoded"] == 2
    assert result["encode_errors"] == 1
    assert result["skipped_no_tokens"] == 0
    assert _bm25_indices(store, ids[1]) is None


def test_backfill_accepts_numpy_encoder_output(store):
    """fastembed 给的是 numpy 数组：空数组不能按真值判定，非空数组要原样转成请求体。"""
    import numpy as np

    ids = _seed(store, [{"data": "空 token"}, {"data": "有 token"}])

    class _MixedEncoder:
        def embed(self, texts):
            out = []
            for text in texts:
                if text == "空 token":
                    out.append(_Sparse(np.array([], dtype=np.int64), np.array([], dtype=np.float32)))
                else:
                    out.append(_Sparse(np.array([7, 9], dtype=np.int64), np.array([0.5, 0.25], dtype=np.float32)))
            return out

    result = backfill.backfill_bm25(store.client, store.collection_name, _MixedEncoder())

    assert result["encoded"] == 1
    assert result["skipped_no_tokens"] == 1
    assert result["encode_errors"] == 0
    assert _bm25_indices(store, ids[1]) == [7, 9]
    assert _bm25_indices(store, ids[0]) is None


def test_backfill_prefers_text_lemmatized_over_data(store):
    ids = _seed(store, [{"data": "原始正文", "text_lemmatized": "归一化正文"}])
    encoder = _Encoder()

    backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert encoder.texts == ["归一化正文"]
    assert _bm25_indices(store, ids[0]) == [len("归一化正文"), ord("归") % 997]


def test_dry_run_reports_without_writing(store, tmp_path):
    ids = _seed(store, _rows(3))
    state_file = str(tmp_path / "state.json")

    result = backfill.backfill_bm25(
        store.client, store.collection_name, _Encoder(), dry_run=True, state_path=state_file
    )

    assert result["scanned"] == 3
    assert result["encoded"] == 3
    assert result["writes"] == 0
    assert not Path(state_file).exists()
    assert all(_bm25_indices(store, point_id) is None for point_id in ids)


def test_require_bm25_store_rejects_unknown_collection(tmp_path):
    path = str(tmp_path / "qdrant")
    store = Qdrant(collection_name="memories", embedding_model_dims=DIMS, path=path)
    store.client.close()

    with pytest.raises(LookupError):
        backfill.require_bm25_store("memories_typo", path=path, dims=DIMS)

    opened = backfill.require_bm25_store("memories", path=path, dims=DIMS)
    assert "memories_typo" not in [c.name for c in opened.client.get_collections().collections]
    opened.client.close()


def test_require_bm25_store_rejects_collection_without_slot(tmp_path):
    path = str(tmp_path / "qdrant")
    store = Qdrant(collection_name="legacy", embedding_model_dims=DIMS, path=path)
    store.client.delete_collection("legacy")
    store.client.create_collection(
        collection_name="legacy",
        vectors_config=VectorParams(size=DIMS, distance=Distance.COSINE),
    )
    store.client.close()

    with pytest.raises(ValueError):
        backfill.require_bm25_store("legacy", path=path, dims=DIMS)


def test_cli_run_and_status_report_progress(tmp_path, capsys, monkeypatch):
    path = str(tmp_path / "qdrant")
    state_file = str(tmp_path / "state.json")
    store = Qdrant(collection_name="memories", embedding_model_dims=DIMS, path=path)
    ids = _seed(store, _rows(3))
    store.client.close()
    encoder = _Encoder()
    # 模型加载属外部依赖：CLI 用例只关心编码器接上之后的流程。
    monkeypatch.setattr(backfill.Qdrant, "_get_bm25_encoder", lambda self: encoder)

    exit_code = backfill.main(["run", "--path", path, "--collection", "memories", "--state-file", state_file])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "scanned=3 encoded=3" in out
    assert "done" in out
    assert len(encoder.texts) == 3

    capsys.readouterr()
    exit_code = backfill.main(["status", "--path", path, "--collection", "memories"])
    assert exit_code == 0
    assert capsys.readouterr().out.strip() == "points=3 with_bm25=3 missing=0 without_text=0"

    reopened = backfill.require_bm25_store("memories", path=path, dims=DIMS)
    assert backfill.scan_coverage(reopened.client, "memories")["with_bm25"] == len(ids)
    reopened.client.close()
