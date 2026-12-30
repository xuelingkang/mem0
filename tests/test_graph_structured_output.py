"""Tests for the graph-bridge structured-output guard (`server/graph-bridge/app.py`).

图桥的 LLM 客户端走 OpenAI 兼容的 `/chat/completions` 结构化输出通道。上游
`OpenAIGenericClient` 负责传输、`response_format` 与对 `JSONDecodeError` 的退避重试；
本仓在其上加一层校验（`normalize_structured_payload`）与有界重问
（`StructuredOutputClient`）。这里钉的是这层的行为：

  * 正常对象与单层 `properties` 包裹被接受（包裹只剥壳、不猜其它形状）；
  * 缺字段、错误类型、非对象、截断/多余内容一律拒绝并抛出显式异常，不补默认值；
  * 不合格时带着拒绝原因重问，次数受 `repair_attempts` 约束，耗尽即抛；
  * `/episodes` 不吞 `StructuredOutputError`（转 500），失败由调用方按失败处理。

图桥镜像不含 SDK 源码，本文件按文件路径导入 `server/graph-bridge/app.py`（目录名带连字符
无法用包导入）；需要 graphiti-core 的用例单独 `importorskip`，纯校验用例只依赖 pydantic。
"""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parent.parent
_APP_PATH = _REPO_ROOT / "server" / "graph-bridge" / "app.py"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_spec = importlib.util.spec_from_file_location("graph_bridge_app_structured", _APP_PATH)
app = importlib.util.module_from_spec(_spec)
sys.modules["graph_bridge_app_structured"] = app
_spec.loader.exec_module(app)


class _EdgeDuplicate(BaseModel):
    """与 graphiti 的 `EdgeDuplicate` 同形的本地模型（纯校验用例不依赖 graphiti）。"""

    duplicate_facts: list[int]
    contradicted_facts: list[int]


class TestStructuredPayloadNormalization:
    """[AC-1] 正常、包裹、缺字段、错误类型、非对象：正反用例各就各位。"""

    def test_normal_object_is_accepted(self):
        payload = {"duplicate_facts": [0, 2], "contradicted_facts": [1]}
        assert app.normalize_structured_payload(payload, _EdgeDuplicate) == payload

    def test_single_properties_wrapper_is_unwrapped(self):
        payload = {"properties": {"duplicate_facts": [0], "contradicted_facts": []}}
        assert app.normalize_structured_payload(payload, _EdgeDuplicate) == {
            "duplicate_facts": [0],
            "contradicted_facts": [],
        }

    def test_wrapper_with_sibling_keys_is_not_guessed(self):
        payload = {"properties": {"duplicate_facts": [0], "contradicted_facts": []}, "type": "object"}
        with pytest.raises(app.StructuredOutputError) as excinfo:
            app.normalize_structured_payload(payload, _EdgeDuplicate)
        assert excinfo.value.reason == "missing_fields"

    def test_wrapper_whose_inner_value_is_not_an_object_is_rejected(self):
        with pytest.raises(app.StructuredOutputError) as excinfo:
            app.normalize_structured_payload({"properties": []}, _EdgeDuplicate)
        assert excinfo.value.reason == "not_object"

    def test_missing_required_field_is_rejected_and_not_filled_with_a_default(self):
        with pytest.raises(app.StructuredOutputError) as excinfo:
            app.normalize_structured_payload({"duplicate_facts": []}, _EdgeDuplicate)
        assert excinfo.value.reason == "missing_fields"
        assert "contradicted_facts" in excinfo.value.detail

    @pytest.mark.parametrize(
        "payload",
        [
            {"duplicate_facts": "none", "contradicted_facts": []},
            {"duplicate_facts": ["0"], "contradicted_facts": []},
            {"duplicate_facts": [True], "contradicted_facts": []},
            {"duplicate_facts": [1.5], "contradicted_facts": []},
            {"duplicate_facts": None, "contradicted_facts": []},
            {"duplicate_facts": [0], "contradicted_facts": [{"idx": 1}]},
        ],
    )
    def test_wrong_types_are_rejected_without_coercion(self, payload):
        with pytest.raises(app.StructuredOutputError) as excinfo:
            app.normalize_structured_payload(payload, _EdgeDuplicate)
        assert excinfo.value.reason == "wrong_type"

    @pytest.mark.parametrize("payload", [["not", "an", "object"], "text", None, 3])
    def test_non_object_payloads_are_rejected(self, payload):
        with pytest.raises(app.StructuredOutputError) as excinfo:
            app.normalize_structured_payload(payload, _EdgeDuplicate)
        assert excinfo.value.reason == "not_object"

    def test_real_graphiti_edge_duplicate_model_is_accepted(self):
        """真实 graphiti 的 `EdgeDuplicate` 模型与严格校验兼容。"""
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        payload = {"duplicate_facts": [0], "contradicted_facts": []}
        assert app.normalize_structured_payload(payload, EdgeDuplicate) == payload

    def test_a_model_with_its_own_properties_field_is_not_unwrapped(self):
        class _WithProperties(BaseModel):
            properties: dict

        payload = {"properties": {"k": "v"}}
        assert app.normalize_structured_payload(payload, _WithProperties) == payload

    def test_nested_graphiti_models_validate_strictly(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.extract_nodes import ExtractedEntities

        payload = {"extracted_entities": [{"name": "张三", "entity_type_id": 0, "episode_indices": [0]}]}
        assert app.normalize_structured_payload(payload, ExtractedEntities) == payload
        with pytest.raises(app.StructuredOutputError) as excinfo:
            app.normalize_structured_payload(
                {"extracted_entities": [{"name": "张三", "entity_type_id": "0"}]}, ExtractedEntities
            )
        assert excinfo.value.reason == "wrong_type"


class _FakeAsyncClient:
    """openai `AsyncOpenAI` 的替身：记录请求并按脚本回放 `message.content`。"""

    def __init__(self, contents):
        self.contents = list(contents)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.contents.pop(0) if self.contents else ""
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice])


def _messages():
    from graphiti_core.prompts.models import Message

    return [
        Message(role="system", content="system prompt"),
        Message(role="user", content="user prompt"),
    ]


def _client(contents, *, repair_attempts=1, mode="json_schema"):
    """用替身传输层构造被测客户端，返回 `(client, fake)`。"""
    from graphiti_core.llm_client.config import LLMConfig

    fake = _FakeAsyncClient(contents)
    client = app._build_structured_llm_client(
        LLMConfig(api_key="test-key", base_url="http://stub.invalid", model="stub-model"),
        structured_output_mode=mode,
        repair_attempts=repair_attempts,
        async_client=fake,
    )
    return client, fake


class TestStructuredOutputClient:
    """[AC-1] 客户端层：通道形态、重问、异常不被吞、输入消息不被改写。"""

    def test_json_schema_mode_requests_native_schema_and_returns_the_validated_object(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        client, fake = _client(['{"duplicate_facts": [0], "contradicted_facts": []}'], mode="json_schema")
        messages = _messages()
        result = asyncio.run(client.generate_response(messages, response_model=EdgeDuplicate, prompt_name="dedupe"))

        assert result == {"duplicate_facts": [0], "contradicted_facts": []}
        assert len(fake.requests) == 1
        response_format = fake.requests[0]["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "EdgeDuplicate"
        assert "schema" in response_format["json_schema"]
        # 上游就地改写 messages（追加 schema 与语言指令），调用方给的原始消息必须保持原样。
        assert [message.content for message in messages] == ["system prompt", "user prompt"]

    def test_json_object_fallback_uses_prompt_injection_and_the_same_validation(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        client, fake = _client(
            ['{"properties": {"duplicate_facts": [], "contradicted_facts": [1]}}'],
            mode="json_object",
        )
        result = asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert result == {"duplicate_facts": [], "contradicted_facts": [1]}
        assert len(fake.requests) == 1
        assert fake.requests[0]["response_format"] == {"type": "json_object"}
        last_user_content = fake.requests[0]["messages"][-1]["content"]
        assert "Respond with a JSON object in the following format" in last_user_content

    def test_wrapped_output_is_unwrapped_without_an_extra_llm_call(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        client, fake = _client(['{"properties": {"duplicate_facts": [0], "contradicted_facts": []}}'])
        result = asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert result == {"duplicate_facts": [0], "contradicted_facts": []}
        assert len(fake.requests) == 1

    def test_invalid_output_is_reasked_with_the_rejection_reason_then_accepted(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        client, fake = _client(
            [
                '{"duplicate_facts": []}',
                '{"duplicate_facts": [], "contradicted_facts": [1]}',
            ]
        )
        result = asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert result == {"duplicate_facts": [], "contradicted_facts": [1]}
        assert len(fake.requests) == 2
        second_messages = fake.requests[1]["messages"]
        assert len(second_messages) == 3
        repair_prompt = second_messages[-1]["content"]
        assert "rejected" in repair_prompt
        assert "missing_fields" in repair_prompt
        assert "contradicted_facts" in repair_prompt
        # 重问请求复用同一 response_format 与同一 schema 注入路径。
        assert fake.requests[1]["response_format"] == fake.requests[0]["response_format"]

    def test_missing_field_raises_after_the_repair_budget_is_exhausted(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        client, fake = _client(['{"duplicate_facts": []}', '{"duplicate_facts": []}'])
        with pytest.raises(app.StructuredOutputError) as excinfo:
            asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert excinfo.value.reason == "missing_fields"
        assert excinfo.value.model_name == "EdgeDuplicate"
        assert len(fake.requests) == 2  # 首次 + 1 次重问，有界

    def test_wrong_type_is_not_coerced_and_is_reported(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        invalid = '{"duplicate_facts": ["0"], "contradicted_facts": []}'
        client, fake = _client([invalid, invalid], repair_attempts=0)
        with pytest.raises(app.StructuredOutputError) as excinfo:
            asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert excinfo.value.reason == "wrong_type"
        assert len(fake.requests) == 1  # repair_attempts=0：不重问、直接抛

    @pytest.mark.parametrize(
        "raw",
        [
            '{"duplicate_facts": [0',  # 截断
            '{"duplicate_facts": [], "contradicted_facts": []}{"duplicate_facts": []}',  # 尾随多余内容
        ],
    )
    def test_malformed_json_raises_malformed_json_without_fabricating(self, monkeypatch, raw):
        graphiti_client = pytest.importorskip("graphiti_core.llm_client.client")
        from tenacity import wait_none

        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        # 上游对 JSONDecodeError 的退避等待（5–120s）在用例里置零，只验重试次数与异常形态。
        monkeypatch.setattr(graphiti_client.LLMClient._generate_response_with_retry.retry, "wait", wait_none())
        client, fake = _client([raw] * 4)

        with pytest.raises(app.StructuredOutputError) as excinfo:
            asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert excinfo.value.reason == "malformed_json"
        # 上游对 JSONDecodeError 的退避重试上限是 4 次尝试；耗尽后直接抛错，不重问、不返回空事实。
        assert len(fake.requests) == 4

    def test_empty_response_raises_empty_response_without_fabricating(self, monkeypatch):
        graphiti_client = pytest.importorskip("graphiti_core.llm_client.client")
        from tenacity import wait_none

        from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

        monkeypatch.setattr(graphiti_client.LLMClient._generate_response_with_retry.retry, "wait", wait_none())
        client, fake = _client([""] * 4)

        with pytest.raises(app.StructuredOutputError) as excinfo:
            asyncio.run(client.generate_response(_messages(), response_model=EdgeDuplicate))

        assert excinfo.value.reason == "empty_response"
        assert len(fake.requests) == 4

    def test_no_response_model_passes_through_untouched(self):
        pytest.importorskip("graphiti_core")
        from graphiti_core.prompts.models import Message

        client, fake = _client(['{"anything": 1}'])
        result = asyncio.run(
            client.generate_response([Message(role="user", content="hi")], response_model=None)
        )
        assert result == {"anything": 1}
        assert fake.requests[0]["response_format"] == {"type": "json_object"}


class TestEpisodesDoesNotSwallowStructuredOutputErrors:
    """[AC-1] `/episodes` 把 `StructuredOutputError` 作为 500 抛出，不吞异常、不返回成功。"""

    def test_structured_output_error_surfaces_as_500(self, monkeypatch):
        pytest.importorskip("graphiti_core")
        from fastapi.testclient import TestClient

        async def _get(group_id):
            return SimpleNamespace(driver=None)

        async def _fail(*args, **kwargs):
            raise app.StructuredOutputError("missing_fields", "EdgeDuplicate", "missing ['contradicted_facts']")

        monkeypatch.setattr(app.registry, "get", _get)
        monkeypatch.setattr(app, "_sync_one", _fail)
        client = TestClient(app.app, raise_server_exceptions=False)

        response = client.post(
            "/episodes",
            json={"uuid": "m1", "group_id": "mem0_probe_structured", "text": "一条事实"},
        )
        assert response.status_code == 500
