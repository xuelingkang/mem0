# fusion-reselection 实测证据

本目录是 `docs/design/fusion-reselection.md` 的原始材料，采集于 2026-12-30。

环境：oneshotbox 容器（Linux aarch64，无 docker）、Python 3.13、`fastembed 0.10.0`、
`qdrant-client 1.21.0`、`jieba 0.42.1`、`mem0ai 2.2.1`（仓库可编辑安装），未装 spaCy。嵌入服务是
内网自托管的 `qwen3-embedding:4b`（OpenAI 兼容端点，2048 维），读取主检出 `server/.env` 的
`EMBEDDER_*`、`MEM0_DECAY_ENABLED`、`MEM0_GRAPH_ENABLED` 与 `MEM0_GRAPH_REQUEST_TIMEOUT_SECONDS`。
所有 Qdrant 写操作发生在本地目录模式的一次性集合；临时工作目录在 `/tmp` 下。

## 脚本与冻结记录

| 文件 | 作用 | 复跑方式 |
| --- | --- | --- |
| `fusion_reselection_corpus.py` | 独立合成标注集：160 条语料、8 个新主题（`tuning` 4 个、`holdout` 4 个）、176 条查询（tuning 72 / holdout 104，holdout 语义问法 48 条）；每主题 20 条语料（事实 5、高词面低相关干扰 3、近似模板 2、标识符 2、中英混合 2、长正文埋点 1、短近义干扰 5）；建龄由 key 确定性映射到 1.0–29.8 天 | 被下面探针导入 |
| `FREEZE.json` | 语料冻结记录：`corpus_sha256 = 351b8f6a5e2e91bd9a560329d7bac84b1a57c856a8416c4ee58219ad33b3f408`、计数、主题切分、冻结时刻与规则 | 探针 `setup` 行复算核对 |
| `fusion_reselection_probe.py` | 服务同构夹具（衰减开、图开、`top_k=20`、`threshold=0.1`、候选池 80）；四策略同口径对比；真实路径核对；tuning 选参；holdout 分桶与整体读数、成对差值与自助法区间、逐条升降、耗时、判据对照、配置消融 | `python fusion_reselection_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |

## 原始输出

`fusion_reselection_probe.txt` 逐行 JSON：`setup`（冻结校验、服务默认项、网格与判据）、`fixture`
（建龄范围、回填 160/160、两个开关）、`path_check`（等权与纯向量各 176/176 与真实路径相同、
`graph_status` 分布、时间因子与实体加成计数）、`snapshot_check`（冻结访问强化的重复性对照与未冻结时
的足迹写入）、`tuning`（基线、加权与 RRF 网格）、`selection`（选中参数点）、`summary`、`deltas`、
`rank_changes`、`latency`、`verdict`、`ablation`、`per_query`、`done`。

## 复现步骤

```bash
# 主检出仓库的 server/.env 提供 EMBEDDER_* 与两个开关；临时材料放 /tmp/<task>/
python docs/design/fusion-reselection-evidence/fusion_reselection_probe.py \
  --env-file /Users/xuelingkang/Documents/Containers/mem0/server/.env \
  --workdir /tmp/fusion-reselection
```

依赖：`fastembed==0.10.0`、`qdrant-client==1.21.0`、`jieba==0.42.1`、仓库可编辑安装（`mem0ai 2.2.1`）。
`Qdrant/bm25` 走 fastembed 纯文本代码路径，离线环境用只含空 `config.json` 的本地模型目录
（`specific_model_path`），与 `docs/design/bm25-hybrid-evidence/` 的做法相同。一次运行约 3 分钟。
