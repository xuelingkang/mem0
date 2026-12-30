# bm25-hybrid 实测证据

本目录是 `docs/design/bm25-hybrid.md` 第 7 节「实测证据」的原始材料，采集于 2026-12-30。

采集环境：oneshotbox 容器（Linux aarch64，无 docker）、Python 3.13、`fastembed 0.10.0`、
`qdrant-client 1.21.0`、`mem0ai 2.2.1`（仓库可编辑安装）。嵌入服务是线上同一个
`qwen3-embedding:4b`（OpenAI 兼容端点，2048 维），读服务端 `.env` 的 `EMBEDDER_*` / `LLM_*`。
所有 Qdrant 写操作都发生在本地目录模式的一次性集合里；对正式集合只发读请求（`bm25_collection_probe.py`）。

## 脚本

| 文件 | 作用 | 复跑方式 |
| --- | --- | --- |
| `bm25_hybrid_corpus.py` | 标注集：36 条语料（33 条属 `eval_tenant_a`、3 条属 `eval_tenant_b`）、29 条查询（配置项 6 / 类名 5 / 长编号 5 / 中文 5 / 语义问法 8）、payload 构造（`text_lemmatized` 走 `lemmatize_for_bm25`） | 被下面两个探针导入 |
| `bm25_tokenize_probe.py` | 分词链实测：`remove_non_alphanumeric` → `SimpleTokenizer` → 英文词干后的 token 序列，以及各类查询与文档的词干交集 | `python bm25_tokenize_probe.py`（只需 fastembed） |
| `bm25_write_probe.py` | 写入路径：`insert` 写 `bm25`、含向量的全量更新重算、仅 payload 更新不重算 | `python bm25_write_probe.py`（只需 fastembed） |
| `bm25_backfill_probe.py` | 隔离 Qdrant 上的存量回填：回填前后逐点核对、幂等重跑、`--max-points` 分段续跑 | `python bm25_backfill_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |
| `bm25_eval_probe.py` | 纯向量与混合的检索对比（Recall@5 / MRR / 耗时）与四项回归（租户隔离、时间过滤、降级、图谱联动） | `python bm25_eval_probe.py --env-file <仓库>/server/.env [--workdir /tmp/...]` |
| `bm25_collection_probe.py` | 集合侧只读清点：`bm25` 槽位配置、点数、稀疏向量覆盖 | `python bm25_collection_probe.py --host <qdrant> --port 6333 --collection memories_qwen3_4b` |

`<仓库>/server/.env` 指主检出的 `server/.env`（`.env` 不入库，worktree 中指向主检出的同名文件）。

模型与网络：`Qdrant/bm25` 的权重为空，编码走 fastembed 的纯文本代码路径；模型仓库里的停用词表在
离线环境取不到，脚本用一个只含空 `config.json` 的本地目录当模型目录（`specific_model_path`），
此时停用词表为空——只影响英文常见词是否被过滤。`bm25_tokenize_probe.txt` 首行的 `stopwords` 字段记录实际条数。

## 原始输出

| 文件 | 对应结论 |
| --- | --- |
| `bm25_collection_probe.txt` | 正式集合 24,846 点、`bm25` 槽 `modifier=idf`、`with_bm25=0`、`without_text=0`（只读清点，点数随并发写入增长） |
| `bm25_tokenize_probe.txt` | 中文整段不切分；标识符折叠与英文词干；40 字符上限（40 位提交号保留、64 位摘要丢弃）；各查询的命中与否 |
| `bm25_write_probe.txt` | `insert` 写稀疏向量（非零项 3 / 1）；含向量的全量更新 3 → 5；仅 payload 更新不重算（正文变、稀疏向量不变） |
| `bm25_backfill_probe.txt` | 回填 36/36、ID/稠密向量/payload 逐点不变、`keyword_search` 由空转 3 条命中、重复执行 0 写入、分段续跑与一次跑完逐点相同 |
| `bm25_eval_probe.txt` | 29 条查询两模式 Recall@5 1.000 / MRR 0.966 逐条名次相同；有 BM25 信号 17/29；耗时中位数 82.63 / 82.80 ms；四项回归读数 |

`bm25_eval_probe.txt` 里 `per_query` 一行是逐条查询的名次与耗时，`tenant_isolation` / `time_filter` /
`degradation` / `graph_linkage` 四行是回归读数。
