# fusion-selection 实测证据

本目录是 `docs/design/fusion-selection.md` 的原始材料，采集于 2026-12-30。

环境：oneshotbox 容器（Linux aarch64，无 docker）、Python 3.13、`fastembed 0.10.0`、
`qdrant-client 1.21.0`、`jieba 0.42.1`、`mem0ai 2.2.1`（仓库可编辑安装）。嵌入服务是内网自托管的
`qwen3-embedding:4b`（OpenAI 兼容端点，2048 维），读取主检出的 `server/.env` 的 `EMBEDDER_*`。
所有 Qdrant 写操作发生在本地目录模式的一次性集合；临时工作目录在 `/tmp` 下。

## 脚本

| 文件 | 作用 | 复跑方式 |
| --- | --- | --- |
| `fusion_selection_corpus.py` | 独立合成标注集：160 条语料、8 个主题（`tuning` 4 个、`holdout` 4 个）、182 条查询（tuning 72 / holdout 110，holdout 语义问法 46 条）；语料类别含事实、高词面低相关干扰、近似模板、标识符、中英混合、长正文埋点与短近义干扰 | 被下面两个探针导入 |
| `fusion_trace_probe.py` | 复现 `q_sem_backfill`、`q_sem_schedule`：逐候选给出两路原始分与参与融合的值、分词、归一化、过滤截断、加成与衰减、最终名次；重放与真实 `Memory.search` 逐条比对 | `python fusion_trace_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |
| `fusion_strategy_probe.py` | 四策略对比（纯向量、当前等权、加权融合、RRF）：同语料、同嵌入、同候选预算；真实路径核对、tuning 选参、holdout 读数、成对差值与自助法区间、升降明细、耗时、判据对照 | `python fusion_strategy_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |

`<仓库>/server/.env` 指主检出的 `server/.env`（`.env` 不入库）。标注集在 `fusion_strategy_probe.py`
的 `setup` 行记录 `corpus_sha256`，参数网格与判据写在脚本常量里，holdout 主题不参与选参。

## 原始输出

| 文件 | 内容 |
| --- | --- |
| `fusion_trace_probe.txt` | `setup`、`fixture`（回填 74/74）、两条 `query_trace`（候选池 60 条全量、关键词命中、查询与目标的分词、参数、过滤与截断、`replay_matches_real`）、`done` |
| `fusion_strategy_probe.txt` | `setup`、`fixture`（回填 160/160）、`path_check`（182/182 等权、182/182 纯向量与真实路径逐条相同）、`tuning` 网格、`selection`、`summary`、`deltas`、`rank_changes`、`latency`、`verdict`、`per_query`、`done` |

## 复现步骤

```bash
# 主检出仓库的 server/.env 提供 EMBEDDER_*；临时材料放 /tmp/<task>/
python docs/design/fusion-selection-evidence/fusion_trace_probe.py \
  --env-file /Users/xuelingkang/Documents/Containers/mem0/server/.env \
  --workdir /tmp/fusion-trace

python docs/design/fusion-selection-evidence/fusion_strategy_probe.py \
  --env-file /Users/xuelingkang/Documents/Containers/mem0/server/.env \
  --workdir /tmp/fusion-strategy
```

依赖：`fastembed==0.10.0`、`qdrant-client==1.21.0`、`jieba==0.42.1`、仓库可编辑安装（`mem0ai 2.2.1`）。
`Qdrant/bm25` 走 fastembed 纯文本代码路径，离线环境用只含空 `config.json` 的本地模型目录
（`specific_model_path`），与 `docs/design/bm25-hybrid-evidence/` 的做法相同。
