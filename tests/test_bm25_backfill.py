"""Tests for the BM25 sparse-vector backfill (`server/backfill_bm25.py`).

设计见 `docs/design/bm25-hybrid.md`。这里钉的是**回填自身的语义**：

  * 只补 `bm25` 命名向量与编码字段：点 ID、稠密向量与既有 payload 字段逐字节不变；
  * 幂等：稀疏向量非空、编码版本与源文本摘要都对得上的点跳过，第二次执行不产生写入；
  * 版本与摘要：旧编码版本写出的点、正文改过而稀疏向量未重算的点会被重算；
  * 断点续跑：状态文件里的游标让中断后的执行从下一批继续，且不重写已补齐的点；
  * 并发更新保护：扫描后被并发写入改过或已补齐的点跳过，不覆盖新结果；
  * 边界：没有检索文本的点跳过、分词后为空（无 token）的点跳过、`dry-run` 不写库；
  * 入口守卫：集合不存在或没有 `bm25` 槽位时拒绝执行，且不新建集合。

被测模块按文件路径导入（`server/` 不是 Python 包）；外部依赖只替换编码器，不重写被测逻辑。
"""

import hashlib
import importlib.util
import json
import sys
import uuid
from pathlib import Path

import pytest
from qdrant_client import models
from qdrant_client.models import Distance, PointStruct, SparseVector, VectorParams

import numpy as np

from mem0.utils import bm25_tokenization as bm25_text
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
META_KEYS = (bm25_text.BM25_ENCODING_FIELD, bm25_text.BM25_SOURCE_HASH_FIELD)


class _Sparse:
    """fastembed SparseEmbedding 的形状：indices / values 两个序列。"""

    def __init__(self, indices, values):
        self.indices = indices
        self.values = values


class _Encoder:
    """确定性编码器：token id 由编码文本长度与首字符决定，便于逐点核对写入了什么。"""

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
            return _Sparse(np.array([], dtype=np.int64), np.array([], dtype=np.float32))
        return _Sparse(
            np.array([len(text), ord(text[0]) % 997], dtype=np.int64),
            np.array([0.5, 0.25], dtype=np.float32),
        )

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
    """取一组点的 ID、稠密向量摘要、既有 payload 摘要与 BM25 编码字段。"""
    records = store.client.retrieve(
        collection_name=store.collection_name, ids=ids, with_payload=True, with_vectors=True
    )
    snapshot = {}
    for record in records:
        dense = record.vector.get("", []) if isinstance(record.vector, dict) else record.vector
        payload = dict(record.payload or {})
        meta = {key: payload.pop(key, None) for key in META_KEYS}
        snapshot[str(record.id)] = {
            "dense": hashlib.sha256(json.dumps([round(float(v), 6) for v in dense]).encode()).hexdigest(),
            "payload": hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
            "payload_keys": sorted(payload.keys()),
            "meta": meta,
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
    after = _snapshot(store, ids)
    for point_id in ids:
        assert after[point_id]["dense"] == before[point_id]["dense"]
        assert after[point_id]["payload"] == before[point_id]["payload"]
        assert after[point_id]["payload_keys"] == before[point_id]["payload_keys"]
        assert after[point_id]["meta"][bm25_text.BM25_ENCODING_FIELD] == bm25_text.BM25_ENCODING_VERSION
        assert _bm25_indices(store, point_id) is not None
    assert backfill.scan_coverage(store.client, store.collection_name) == {
        "points": len(ids),
        "with_bm25": len(ids),
        "current": len(ids),
        "stale": 0,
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
    assert backfill.scan_coverage(store.client, store.collection_name)["current"] == 2

    second = backfill.backfill_bm25(
        store.client, store.collection_name, _Encoder(), batch_size=2, state_path=state_file
    )

    assert second["scanned"] == len(ids) - 2
    assert second["skipped_existing"] == 0
    assert second["encoded"] == len(ids) - 2
    assert backfill.scan_coverage(store.client, store.collection_name)["current"] == len(ids)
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
    assert sorted(encoder.texts) == sorted(
        [bm25_text.prepare_bm25_text("有正文的点"), bm25_text.prepare_bm25_text("只有归一化文本")]
    )
    assert _bm25_indices(store, ids[1]) is None
    coverage = backfill.scan_coverage(store.client, store.collection_name)
    assert coverage == {
        "points": 3,
        "with_bm25": 2,
        "current": 2,
        "stale": 0,
        "missing": 1,
        "without_text": 1,
    }


def test_backfill_skips_text_without_tokens_and_isolates_encoder_errors(store):
    rows = [
        {"data": "《》——"},
        {"data": "正常文本"},
        {"data": "编码器会抛错的文本"},
    ]
    ids = _seed(store, rows)
    encoder = _Encoder(empty_for={bm25_text.prepare_bm25_text("《》——")})
    encoder.fail_texts = {bm25_text.prepare_bm25_text("编码器会抛错的文本")}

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
    encoder.fail_texts = {bm25_text.prepare_bm25_text("第二条")}

    result = backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert result["encoded"] == 2
    assert result["encode_errors"] == 1
    assert result["skipped_no_tokens"] == 0
    assert _bm25_indices(store, ids[1]) is None


def test_backfill_accepts_numpy_encoder_output(store):
    """fastembed 给的是 numpy 数组：空数组不能按真值判定，非空数组要原样转成请求体。"""
    ids = _seed(store, [{"data": "空的"}, {"data": "有 token"}])
    empty_text = bm25_text.prepare_bm25_text("空的")
    assert empty_text == ""

    class _MixedEncoder:
        def embed(self, texts):
            out = []
            for text in texts:
                if text == empty_text:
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
    expected = bm25_text.prepare_bm25_text("归一化正文")

    backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert encoder.texts == [expected]
    assert _bm25_indices(store, ids[0]) == [len(expected), ord(expected[0]) % 997]


def test_backfill_segments_chinese_runs_before_encoding(store):
    """中文正文编码前按 jieba 切词：编码器收到的文本含空格分隔的中文词。"""
    text = "容器重启后需要重新挂载数据卷"
    ids = _seed(store, [{"data": text, "text_lemmatized": text}])
    encoder = _Encoder()

    backfill.backfill_bm25(store.client, store.collection_name, encoder)

    sent = encoder.texts[0]
    assert sent != text
    assert " " in sent
    tokens = sent.split(" ")
    assert "挂载" in tokens and "数据" in tokens
    assert _bm25_indices(store, ids[0]) is not None


def test_backfill_reencodes_points_with_stale_encoding_version(store):
    """旧分词规则写出的点（编码版本落后）按当前规则重算，而不是当成已补齐跳过。"""
    text = "线上容器重启后需要重新挂载数据卷"
    point_id = str(uuid.uuid4())
    payload = {
        "data": text,
        "text_lemmatized": text,
        bm25_text.BM25_ENCODING_FIELD: bm25_text.BM25_ENCODING_VERSION - 1,
        bm25_text.BM25_SOURCE_HASH_FIELD: bm25_text.source_hash(text),
    }
    store.client.upsert(
        collection_name=store.collection_name,
        points=[
            PointStruct(
                id=point_id,
                vector={"": _dense(0), "bm25": SparseVector(indices=[1], values=[0.5])},
                payload=payload,
            )
        ],
    )
    before = _snapshot(store, [point_id])

    result = backfill.backfill_bm25(store.client, store.collection_name, _Encoder())

    assert result["encoded"] == 1
    assert result["skipped_existing"] == 0
    after = _snapshot(store, [point_id])
    assert after[point_id]["meta"][bm25_text.BM25_ENCODING_FIELD] == bm25_text.BM25_ENCODING_VERSION
    assert after[point_id]["dense"] == before[point_id]["dense"]
    assert after[point_id]["payload"] == before[point_id]["payload"]
    assert _bm25_indices(store, point_id) != [1]
    coverage = backfill.scan_coverage(store.client, store.collection_name)
    assert coverage["current"] == 1 and coverage["stale"] == 0


def test_backfill_reencodes_points_whose_text_changed_after_encoding(store):
    """正文改过而稀疏向量没重算的点（源文本摘要不符）会被重算。"""
    old_text = "旧正文内容"
    new_text = "新正文内容已经改写"
    point_id = str(uuid.uuid4())
    payload = {
        "data": new_text,
        "text_lemmatized": new_text,
        bm25_text.BM25_ENCODING_FIELD: bm25_text.BM25_ENCODING_VERSION,
        bm25_text.BM25_SOURCE_HASH_FIELD: bm25_text.source_hash(old_text),
    }
    store.client.upsert(
        collection_name=store.collection_name,
        points=[
            PointStruct(
                id=point_id,
                vector={"": _dense(0), "bm25": SparseVector(indices=[1], values=[0.5])},
                payload=payload,
            )
        ],
    )
    encoder = _Encoder()

    result = backfill.backfill_bm25(store.client, store.collection_name, encoder)

    assert result["encoded"] == 1
    assert encoder.texts == [bm25_text.prepare_bm25_text(new_text)]
    record = store.client.retrieve(
        collection_name=store.collection_name, ids=[point_id], with_payload=True, with_vectors=True
    )[0]
    assert record.payload[bm25_text.BM25_SOURCE_HASH_FIELD] == bm25_text.source_hash(new_text)
    assert list(record.vector["bm25"].indices) != [1]


def test_backfill_skips_point_updated_while_encoding(store):
    """扫描后、写入前被并发改写（且已由写入路径补齐）的点不被回填覆盖。"""
    original_text = "原始正文：容器重启后重新挂载数据卷"
    new_text = "并发更新后的正文：重新挂载日志卷"
    ids = _seed(store, [{"data": original_text, "text_lemmatized": original_text, "user_id": "u1"}])
    point_id = ids[0]
    writer_encoder = _Encoder()
    store._bm25_encoder = writer_encoder

    class _RacingEncoder:
        def __init__(self):
            self.inner = _Encoder()
            self.fired = False
            self.concurrent_record = None

        def embed(self, texts):
            if not self.fired:
                self.fired = True
                # 模拟并发写入：回填已按旧正文编码，此时写入路径把正文与稀疏向量一起换成新值。
                store.update(
                    vector_id=point_id,
                    vector=_dense(99),
                    payload={"data": new_text, "text_lemmatized": new_text, "user_id": "u1"},
                )
                self.concurrent_record = store.client.retrieve(
                    collection_name=store.collection_name, ids=[point_id], with_payload=True, with_vectors=True
                )[0]
            return self.inner.embed(texts)

    racing = _RacingEncoder()
    result = backfill.backfill_bm25(store.client, store.collection_name, racing)

    assert result["scanned"] == 1
    assert result["encoded"] == 0
    assert result["skipped_changed"] == 1
    assert result["writes"] == 0
    record = store.client.retrieve(
        collection_name=store.collection_name, ids=[point_id], with_payload=True, with_vectors=True
    )[0]
    assert record.payload["text_lemmatized"] == new_text
    assert record.payload[bm25_text.BM25_SOURCE_HASH_FIELD] == bm25_text.source_hash(new_text)
    assert list(record.vector["bm25"].indices) == list(racing.concurrent_record.vector["bm25"].indices)
    assert list(record.vector[""]) == list(racing.concurrent_record.vector[""])


def test_backfill_operations_pass_qdrant_model_validation(store, monkeypatch):
    """写回请求体必须能通过 qdrant-client 的 UpdateOperations 校验（包装层不能省）。"""
    ids = _seed(store, [{"data": "校验请求体", "text_lemmatized": "校验请求体"}])
    captured = []
    original = store.client.batch_update_points

    def recording(**kwargs):
        captured.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(store.client, "batch_update_points", recording)
    backfill.backfill_bm25(store.client, store.collection_name, _Encoder())

    assert len(captured) == 1
    operations = captured[0]["update_operations"]
    validated = models.UpdateOperations(operations=operations)
    assert len(validated.operations) == 2  # 一次 UpdateVectors + 一次 SetPayload
    assert isinstance(validated.operations[0], models.UpdateVectorsOperation)
    assert isinstance(validated.operations[1], models.SetPayloadOperation)
    assert _bm25_indices(store, ids[0]) is not None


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
    assert capsys.readouterr().out.strip() == (
        "points=3 with_bm25=3 current=3 stale=0 missing=0 without_text=0"
    )

    reopened = backfill.require_bm25_store("memories", path=path, dims=DIMS)
    assert backfill.scan_coverage(reopened.client, "memories")["current"] == len(ids)
    reopened.client.close()
