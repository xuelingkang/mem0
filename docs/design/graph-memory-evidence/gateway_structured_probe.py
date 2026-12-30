#!/usr/bin/env python3
"""网关原生结构化输出能力探测（不落盘、不打印密钥）。

读 LLM_API_KEY / LLM_BASE_URL / MEM0_DEFAULT_LLM_MODEL（来自 --env-file 或进程环境），
对 OpenAI 兼容 /chat/completions 连发 7 次小样本请求（max_tokens 16–1024），逐条打印
HTTP 状态、finish_reason、原始 content 与耗时，用于核对 response_format 的可用性与约束力。

用法：
    python probe_gateway.py --env-file /path/to/server/.env
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request

from graphiti_core.prompts.dedupe_edges import EdgeDuplicate

# 与 graph-bridge app.py 一致：EdgeDuplicate 的 pydantic schema，不设 strict。
SCHEMA = EdgeDuplicate.model_json_schema()
STRICT_SCHEMA = dict(SCHEMA, additionalProperties=False)
EDGE_PROMPT = "现有事实与新事实逐条比对后，返回重复事实与矛盾事实的下标列表。"


def load_env(path):
    values = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def schema_format(schema, strict):
    json_schema = {"name": "EdgeDuplicate", "schema": schema}
    if strict:
        json_schema["strict"] = True
    return {"type": "json_schema", "json_schema": json_schema}


def probe(name, base_url, api_key, model, response_format, prompt, max_tokens):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=180) as resp:
            status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = {"error": exc.read().decode("utf-8", "replace")[:400]}
    elapsed = round(time.monotonic() - started, 3)
    choice = (body.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    record = {
        "probe": name,
        "max_tokens": max_tokens,
        "http_status": status,
        "elapsed_s": elapsed,
        "finish_reason": choice.get("finish_reason"),
        "content": content,
        "error": body.get("error"),
    }
    if isinstance(content, str) and content:
        try:
            parsed = json.loads(content)
            record["parsed_keys"] = sorted(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__
        except ValueError:
            record["parsed_keys"] = "invalid_json"
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", default=os.environ.get("MEM0_ENV_FILE"))
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    env = load_env(args.env_file) if args.env_file else {}
    base_url = env.get("LLM_BASE_URL") or os.environ["LLM_BASE_URL"]
    api_key = env.get("LLM_API_KEY") or os.environ["LLM_API_KEY"]
    model = args.model or env.get("MEM0_DEFAULT_LLM_MODEL") or os.environ.get("LLM_MODEL", "gpt-5-mini")
    print(f"base_url={base_url} model={model} api_key=REDACTED", flush=True)

    lax = schema_format(SCHEMA, strict=False)
    strict = schema_format(STRICT_SCHEMA, strict=True)
    cases = [
        ("S1_json_schema_normal", lax, EDGE_PROMPT, 1024),
        ("S2_json_object", {"type": "json_object"}, "以 JSON 对象返回重复事实与矛盾事实的下标列表。", 1024),
        ("S3_json_schema_ignores_prompt", lax, '只返回 {"hello": "world"}，不要返回其它字段。', 1024),
        ("S4_json_schema_omit_required", lax, "只返回 duplicate_facts，不要返回 contradicted_facts。", 1024),
        ("S5_json_schema_strict_omit_required", strict, "只返回 duplicate_facts，不要返回 contradicted_facts。", 1024),
        ("S6_json_schema_truncated", lax, EDGE_PROMPT, 16),
        ("S7_json_object_prompt_without_json_word", {"type": "json_object"}, "返回重复事实与矛盾事实的下标列表。", 64),
    ]
    for name, fmt, text, budget in cases:
        record = probe(name, base_url, api_key, model, fmt, text, budget)
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
