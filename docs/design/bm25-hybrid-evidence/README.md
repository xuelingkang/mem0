# bm25-hybrid 实测证据

本目录是 `docs/design/bm25-hybrid.md` 第 7 节「实测证据」的原始材料，采集于 2026-12-30。

采集环境：oneshotbox 容器（Linux aarch64，无 docker）、Python 3.13、`fastembed 0.10.0`、
`qdrant-client 1.21.0`、`jieba 0.42.1`、`mem0ai 2.2.1`（仓库可编辑安装）。嵌入服务是线上同一个
`qwen3-embedding:4b`（OpenAI 兼容端点，2048 维），读服务端 `.env` 的 `EMBEDDER_*` / `LLM_*`。
所有 Qdrant 写操作都发生在本地目录模式的一次性集合里；正式集合只有上一轮留下的只读清点
（`bm25_collection_probe.txt`），本轮容器无内网可达，未重跑。

## 脚本

| 文件 | 作用 | 复跑方式 |
| --- | --- | --- |
| `bm25_hybrid_corpus.py` | 标注集：74 条语料（71 条属 `eval_tenant_a`、3 条属 `eval_tenant_b`）、45 条查询（原 29 条：配置项 6 / 类名 5 / 长编号 5 / 中文 5 / 语义问法 8；新增 16 条：中文局部 9 / 混合词 3 / 近似干扰 4）、payload 构造（`text_lemmatized` 走 `lemmatize_for_bm25`） | 被下面几个探针导入 |
| `bm25_tokenize_probe.py` | 分词链实测：旧规则（fastembed 原链）与当前规则（`prepare_bm25_text`：jieba 切词 + 中文停用词与单字过滤）的 token、词干、非零项数与查询命中 | `python bm25_tokenize_probe.py`（需 fastembed、jieba） |
| `bm25_write_probe.py` | 写入路径：`insert` 写 `bm25` 与编码字段、中文局部与标识符查询命中、含向量更新重算、仅 payload 更新后源文本摘要与正文不一致 | `python bm25_write_probe.py`（需 fastembed、jieba） |
| `bm25_backfill_probe.py` | 隔离 Qdrant 上的存量回填：回填前后逐点核对、幂等重跑、`--max-points` 分段续跑、旧编码版本重算、扫描后并发更新保护 | `python bm25_backfill_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |
| `bm25_eval_probe.py` | 三种模式对比（`vector_only` / `bm25_v1` / `bm25_v2`）的 Recall@5 / MRR / 耗时 / 排序变化与关键词一路名次；版本混用守卫、写入路径、租户隔离、时间过滤、降级、图谱联动 | `python bm25_eval_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |
| `bm25_collection_probe.py` | 集合侧只读清点：`bm25` 槽位配置、点数、稀疏向量覆盖 | `python bm25_collection_probe.py --host <qdrant> --port 6333 --collection memories_qwen3_4b` |

`<仓库>/server/.env` 指主检出的 `server/.env`（`.env` 不入库）。

模型与网络：`Qdrant/bm25` 的权重为空，编码走 fastembed 的纯文本代码路径；模型仓库里的停用词表在
离线环境取不到，脚本用一个只含空 `config.json` 的本地目录当模型目录（`specific_model_path`），
此时英文停用词表为空——只影响英文常见词是否被过滤。中文分词与停用词由
`mem0.utils.bm25_tokenization` 决定，`bm25_tokenize_probe.txt` 首行的 `stopwords` /
`zh_stopwords` 字段记录实际条数。

## 原始输出

| 文件 | 对应结论 |
| --- | --- |
| `bm25_collection_probe.txt` | 正式集合 24,846 点、`bm25` 槽 `modifier=idf`、`with_bm25=0`、`without_text=0`（只读清点，点数随并发写入增长） |
| `bm25_tokenize_probe.txt` | 旧规则下中文整段不切分、局部中文查询无交集；当前规则下切词并滤掉停用词与单字，局部中文查询命中；标识符与 40 位提交号保留、40 字符上限 |
| `bm25_write_probe.txt` | `insert` 写 `bm25`（6 个非零项）与编码字段（`bm25_encoding=2`、源文本摘要匹配）；中文局部与标识符查询命中；含向量更新重算并更新摘要；仅 payload 更新后摘要与正文不一致 |
| `bm25_backfill_probe.txt` | 回填 74/74、ID/稠密向量/既有 payload 逐点不变、`meta_bad=[]`、中文局部 `keyword_search` 由空转 5 条命中、重复执行 0 写入、分段续跑一致、旧版本点重算、并发更新点被跳过（`skipped_changed=1`）且保留并发写入 |
| `bm25_eval_probe.txt` | 45 条查询三模式对比：Recall@5 0.889 / 0.889 / 0.978，MRR 0.844 / 0.844 / 0.916，中位耗时 88.43 / 89.55 / 90.16 ms；排名变化改善 5 条、退化 2 条、不变 38 条；版本混用守卫、写入路径、四项回归读数 |

`bm25_eval_probe.txt` 的 JSON 行：`setup` 标注集与环境；`fixture` 三份集合的覆盖与回填统计；
`summary` 三模式按类别汇总；`rank_changes` 逐模式排名变化；`per_query` 逐条查询的三模式名次、
耗时、`bm25_score` 与关键词一路名次；`store_micro_latency` 存储侧耗时；`write_path`、`version_isolation`、
`tenant_isolation`、`time_filter`、`degradation`、`graph_linkage` 为附加核验；`done` 收尾。
