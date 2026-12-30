# bm25-hybrid（mem0 自托管记忆：BM25 稀疏向量的混合召回与存量补齐）

本文记录自托管 mem0 检索里 BM25 关键词一路的现状：上游实现已经具备的写入与融合能力、
本仓库补上的存量回填入口、分词与写入的实测读数、纯向量与混合的对比结果，以及上线与核查步骤。

整理时间：2026-12-30。基线：`75eb62ce`（父卡交付头；其祖先 `376a7d94` 是本轮同步上游后的提交）。
实测证据在 `docs/design/bm25-hybrid-evidence/`，本文引用的每个读数都能在该目录的原始输出里找到。

---

# 1. 概况

## 1.1 背景

正式集合 `memories_qwen3_4b` 有 `bm25` 稀疏向量槽位（`modifier=idf`，稠密向量 2048 维 Cosine），
但点上的稀疏向量全为空：只读清点 24,846 个点（清点时刻读数，点数随并发写入增长），带非空 `bm25` 的 0 个（`bm25_collection_probe.txt`）。
混合检索的关键词一路因此拿不到任何候选——它在候选池里永远贡献 0 分。

## 1.2 目标

BM25 混合召回在自托管检索里真实生效：新写入的记忆带上稀疏向量，存量点补齐，检索入口带着
关键词一路走完整条打分链；稠密向量、payload、点 ID 与图谱记录都不动。

## 1.3 范围

| 面 | 归属 | 本文的处理 |
| --- | --- | --- |
| 写入与检索融合（`Qdrant.insert`/`update`/`keyword_search`、`Memory.search`、`score_and_rank`） | 上游 mem0，已随 2.2.1 同步进仓库 | §2 复核现状，不改造 |
| 存量回填入口 | 本仓库新增（`server/backfill_bm25.py`） | §3 |
| 评测与回归 | 本仓库（`docs/design/bm25-hybrid-evidence/`） | §4 |
| 依赖与上线核查 | 本仓库（`server/requirements.txt`） | §5 |

---

# 2. 复用面：上游实现的现状

## 2.1 集合与写入

- 建集合时带稀疏槽：`Qdrant.create_col` 用 `sparse_vectors_config={"bm25": SparseVectorParams(modifier=IDF)}`；
  既有集合读回 `config.params.sparse_vectors` 判定 `_has_bm25_slot`，没有槽位的旧集合会在启动时警告一次，
  之后只写稠密向量，语义检索照常。
- `insert`：按 payload 的 `text_lemmatized`（缺省取 `data`）**批量**编码，一请求写成
  `{"": 稠密向量, "bm25": 稀疏向量}`；空文本或编码失败的点只写稠密向量。
- `update(vector, payload)`：文本变了就重算稀疏向量；`update(payload)` 只改 payload，稀疏向量不重算。
  写入实测（`bm25_write_probe.txt`）：新增两点 `bm25` 非零项 3 与 1；含向量的全量更新后 3 → 5；
  仅 payload 更新后稠密向量与非零项数都没变，正文改了而稀疏向量仍指向旧文本。

## 2.2 分词链（fastembed `Qdrant/bm25`）

编码是纯文本处理，没有模型权重：`remove_non_alphanumeric` 把标点换成空格 → `SimpleTokenizer`
（`re.findall(r"\w+", text.lower())`）→ 英文 Snowball 词干 → 超过 40 字符的词丢弃 → 词频乘饱和项，
token 用 `mmh3` 哈希成稀疏索引（IDF 由 Qdrant 侧按 `modifier=idf` 施加）。实测读数
（`bm25_tokenize_probe.txt`）：

| 样例 | token（词干后） | 结论 |
| --- | --- | --- |
| `助手于 2026-12-15 承认上一轮判断错误：它把 .md 旧缓存当成了「文档中心的另一套现行流程」。` | `助手于` `2026` `12` `15` `承认上一轮判断错误` `它把` `md` `旧缓存当成了` `文档中心的另一套现行流程` | 中文连续串不切分，整段算一个词 |
| `MEM0_GRAPH_ENABLED 打开后 graph.endpoint 必须可达` | `mem0_graph_en` `打开后` `graph` `endpoint` `必须可达` | 下划线保留、点号切成两词；英文词干动到大写词尾（`ENABLED` → `en`） |
| `QdrantBackfill 调用 SearchRequest.top_k 参数` | `qdrantbackfil` `调用` `searchrequest` `top_k` `参数` | 类名折叠大小写并过英文词干 |
| `commit 376a7d94760a1d3d2267480b813ffda34c481fea 是本次基线` | `commit` `376a7d94…481fea`(40) `是本次基线` | 40 位的提交号保留 |
| `镜像摘要 sha256:6f1c2a9b…5e6f70 与上传清单一致` | `镜像摘要` `sha256` `与上传清单一致`（64 位摘要被丢弃） | 超过 40 字符的词不进表 |

查询走同一条链，所以命中与否只看「查询的词干集合与文档的词干集合是否有交集」：
整段中文命中（查询「文档中心的另一套现行流程」命中）、部分中文不命中（查询「文档中心的流程」无交集）、
配置项与类名命中、40 位提交号命中、64 位摘要两侧都被丢弃故无命中。

英文停用词表来自模型快照（`{language}.txt`）。离线环境取不到快照时以空表运行，这一点影响英文常见词
是否被过滤，不影响上面这条链的任何一步；`bm25_tokenize_probe.txt` 首行的 `stopwords` 字段记录实际条数。

## 2.3 检索与融合

`Memory.search`（`mem0/memory/main.py:2150`）→ `_search_vector_store`（同文件 `:2419`）：

1. 语义检索取 `max(top_k*4, 60)` 个候选；`keyword_search` 用同一套 `filters` 取同样多的候选；
2. 关键词原始分按查询词数取 sigmoid 参数（≤3 词 5.0/0.7，≤6 词 7.0/0.6，≤9 词 9.0/0.5，≤15 词 10.0/0.5，其余 12.0/0.5）归一化到 [0,1]；
3. `score_and_rank` 做加性融合 `(semantic + bm25 + entity + graph) / max_possible`；有关键词信号时分母从 1.0 变 2.0；
   阈值先卡语义分，卡掉的候选不会因关键词加分复活；
4. 时间因子（decay）在图与关键词之后乘上，是乘子不是过滤。

HTTP 面的入口是 `POST /search`（`server/main.py:823`），它调的就是同一个 `Memory.search`；
异步面 `AsyncMemory._search_vector_store`（`:4231`）是同构实现。

关键词一路没有独立开关，是否能出分由三件事决定：集合有 `bm25` 槽、编码器可用、点上有非空稀疏向量。
三者的缺失都退回纯向量（§4.3）。

---

# 3. 存量回填（`server/backfill_bm25.py`）

## 3.1 入口

```
python /app/backfill_bm25.py status                     # 清点：points / with_bm25 / missing / without_text
python /app/backfill_bm25.py run --state-file /app/history/bm25_backfill_state.json
```

- 写面只有 `update_vectors(points=[PointVectors(id, vector={"bm25": …})])`：只动 `bm25` 命名向量，
  稠密向量、payload、点 ID 与图谱记录都不在请求里。不重新嵌入。
- 待编码文本的取法与写入路径同序：`text_lemmatized` → `data`；两者都没有的点记为 `without_text` 并跳过。
- 编码器复用 `Qdrant._get_bm25_encoder()`（与写入路径同一个），编码失败的文本按条计入 `encode_errors`，
  分词后没有 token 的文本计入 `skipped_no_tokens`，两者都不中断整轮。
- 前置校验：集合不存在或无 `bm25` 槽 → 退出码 2（并且不会新建集合）；编码器不可用 → 退出码 2。
- 开关：`--path` 走本地目录、`--host/--port` 走服务端；`--batch-size`、`--max-points`（分段执行）、
  `--dry-run`（只清点不写）、`--state-file`。

## 3.2 幂等与续跑

- 点上已有非空 `bm25` 即跳过（`skipped_existing`），重复执行的写入数为 0。
- 状态文件每批落一次（`version` / `offset` / `stats`，先写临时文件再改名）；`offset` 是上一批完成后的
  `next_page_offset`，重跑从该游标继续。状态文件损坏或版本不符按从头开始处理，已补齐的点自然被跳过。
- 状态文件只在 `run` 且非 `--dry-run` 时写。

## 3.3 实测（隔离 Qdrant，36 个点）

| 阶段 | 读数 |
| --- | --- |
| 回填前 | 36 点、`with_bm25=0`、`missing=36`；`keyword_search("MEM0_DECAY_ENABLED 控制什么")` 返回空列表 |
| 一次跑完（`--batch-size 8`） | `scanned=36` `encoded=36` `writes=5`；`with_bm25=36`；ID、稠密向量摘要、payload 摘要与 payload 键集合逐点不变；`keyword_search` 返回 3 条（`time_new` / `time_old` / `cfg_decay`） |
| 再跑一次 | `scanned=36` `encoded=0` `skipped_existing=36` `writes=0`；稀疏向量逐点不变 |
| 分段续跑（先 `--max-points 8`） | 第一段 `encoded=8`、状态文件 `offset` 指向第 9 点；第二段 `scanned=28` `encoded=28` `resumed=1`；最终 36/36，稀疏向量与一次跑完逐点相同 |

原始输出：`bm25_backfill_probe.txt`。隔离集合的语料与线上同形：走 `Qdrant.insert` 写入，编码器处于
「已试过且不可用」的哨兵态，所以点上有稠密向量、没有稀疏向量。

---

# 4. 检索对比与回归

## 4.1 标注集与口径

`bm25_hybrid_corpus.py` 定义了 36 条语料（33 条属 `eval_tenant_a`，3 条属 `eval_tenant_b`）与 29 条查询，
按五类分桶：配置项 6、类名 5、长编号 5、中文 5、语义问法 8。每条查询只标一个目标点；同类里有同模板换
标识符的近邻点作为干扰项。

两份同源集合：`vector_only` 是存量形态（点只有稠密向量），`hybrid` 在它之上跑过 §3 的回填。两集合用
同一批查询、同一 `top_k=5`、同一过滤条件，从 `Memory.search` 进；每条查询连跑 3 次取中位数耗时。

## 4.2 结果

| 类别 | n | Recall@5（纯向量 / 混合） | MRR（纯向量 / 混合） | 有 BM25 信号的查询 |
| --- | --- | --- | --- | --- |
| 配置项 | 6 | 1.000 / 1.000 | 1.000 / 1.000 | 6 / 6 |
| 类名 | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 5 / 5 |
| 长编号 | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 5 / 5 |
| 中文 | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1 / 5 |
| 语义问法 | 8 | 1.000 / 1.000 | 0.875 / 0.875 | 0 / 8 |
| 合计 | 29 | 1.000 / 1.000 | 0.966 / 0.966 | 0 → 17 |

- 两模式的名次逐条相同（29/29）：2 条语义问法查询目标排第 2，其余 27 条排第 1。该规模（36 点、
  单租户 33 点、qwen3-embedding:4b）下纯向量已把目标点排到首位，BM25 带来的排名变化为 0。
- 关键词一路的作用面体现在「有信号」的条数：配置项、类名、长编号全数给分，中文只有含 `amt_pre_pay_id`
  的那条给分，语义问法 0 条——与 §2.2 的分词结论一致（中文不切分、纯语义问法没有词面交集）。
  有信号时 `max_possible_score` 从 1.0 变 2.0。
- 耗时：`Memory.search` 中位数 82.63 ms（纯向量）/ 82.80 ms（混合，单次采样，随运行环境波动）；存储侧 `keyword_search` 中位数
  1.10 ms、稠密检索 2.48 / 2.70 ms（同一条查询各 5 次）。这两条读数里嵌入请求占大头。

原始输出：`bm25_eval_probe.txt`（含逐条查询的名次、耗时与 `score_details`）。

## 4.3 回归四项

| 项 | 做法 | 读数 |
| --- | --- | --- |
| 租户隔离 | 两租户共用标识符（`MEM0_DECAY_ENABLED`、`SearchRequest`、`t_4ec095eb`） | `tenant_a` 查询 top10 全属 A、`tenant_b` 查询全属 B；有 BM25 分的只有 A 的 `cfg_decay` 与 `time_new`；跨租户泄漏 false |
| 时间过滤 | 同一标识符的旧结论 `valid_at=2026-01-02 / invalid_at=2026-03-01` 与现行结论 `valid_at=2026-03-01` | 默认读只给现行；`as_of=2026-02-01` 只给旧结论；`as_of=2026-04-01` 只给现行；`include_invalidated=true` 两条都给。四种口径两模式逐项相同 |
| 降级 | 编码器不可用（哨兵态）/ 集合无 `bm25` 槽 / 稀疏查询抛错 | 三种情况结果 id 与纯向量逐条相同；`bm25_score` 全 0；`max_possible_score` 回到 1.0 |
| 图谱联动 | 打开 `graph` 段，图检索返回指向 `cfg_decay` 的事实 | `graph_boost=0.5`、`graph_facts=1`、`graph_status=ok` 两模式相同；混合侧另有 `bm25_score=0.9639`，`max_possible_score` 1.5 → 2.5 |

---

# 5. 依赖、上线与核查

## 5.1 依赖

- `server/requirements.txt` 增 `fastembed>=0.3.1`。SDK 只在 `extras` 组声明它，而 mem0 镜像建的是
  `pip install -e .[graph]`，所以线上容器此前没有编码器——这与「24,846 点 0 条稀疏向量」的读数一致。
- 模型：`Qdrant/bm25` 在首次编码时从 HuggingFace 取到 `FASTEMBED_CACHE_PATH`（未设时是
  `/tmp/fastembed_cache`，容器重建即丢）。预热命令：

  ```
  docker exec <mem0 容器> python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"
  ```

  未预热时，编码器不可用会让 `run` 以退出码 2 拒绝执行，不会写出半套数据。

## 5.2 上线步骤（本次未执行）

1. 重建 mem0 镜像（`server/requirements.txt` 变更），或先在不重启检索服务的前提下把 `fastembed` 装进容器做验证；
2. 预热模型缓存并固定 `FASTEMBED_CACHE_PATH`（否则容器重建后首次检索要现场下载）；
3. 记基线：`python /app/backfill_bm25.py status`；
4. 回填：`python /app/backfill_bm25.py run --state-file /app/history/bm25_backfill_state.json`
   （中断后同一条命令续跑；有并发写入时 `missing` 只减不增，新增点由写入路径自己带稀疏向量）；
5. 复核：`status` 的 `with_bm25` 与 `points` 同步上升，`without_text=0`。

## 5.3 核查步骤

- 覆盖：`status` — `missing` 应为 0（并发写入期间允许只剩新增点）。
- 检索：任取一条含配置项或类名的查询走 `/search`，`explain=true` 看 `score_details.bm25_score > 0` 与
  `max_possible_score=2.0`；中文整段匹配才会给分（§2.2）。
- 不动既有数据：回填前后各取一次 `points/scroll`（`with_payload=true, with_vectors=["bm25",""]`）快照，
  比 ID、稠密向量与 payload 的摘要（`bm25_backfill_probe.py` 的做法）。
- 降级：关掉编码器（或换回无 `bm25` 槽的集合）时，`bm25_score` 全 0、`max_possible_score=1.0`，结果与纯向量逐条相同。

## 5.4 回退

回填只加了 `bm25` 命名向量，回退就在 Qdrant 上删掉该命名向量，稠密向量与 payload 不受影响：

```python
client.delete_vectors(collection_name, vectors=["bm25"],
                      points=FilterSelector(filter=Filter(must=[FieldCondition(key="user_id", match=MatchValue(value="…"))])))
```

（隔离集合实测：删后点仍可稠密检索，payload 原样保留。）

---

# 6. 各文件改动点

| 文件 | 改动 |
| --- | --- |
| `server/backfill_bm25.py` | 新增：存量回填入口（`status` / `run`）、幂等与状态文件续跑、集合与槽位守卫 |
| `tests/test_bm25_backfill.py` | 新增：12 条用例（回填不动点、幂等、续跑、空文本/无 token/编码异常、numpy 编码器输出、dry-run、入口守卫、CLI） |
| `server/requirements.txt` | 增 `fastembed>=0.3.1` 及其说明 |
| `docs/design/bm25-hybrid.md` | 新增：本文 |
| `docs/design/bm25-hybrid-evidence/` | 新增：标注集、5 个探针与 5 份原始输出（另加目录说明 `README.md`） |
| `patches/mem0-local.patch` | 刷新（本地提交区间原样落盘） |

---

# 7. 实测证据

| 文件 | 结论 |
| --- | --- |
| `bm25_collection_probe.py` / `.txt` | 正式集合的槽位配置与覆盖：24,846 点、`bm25` 槽 `modifier=idf`、`with_bm25=0`（只读清点） |
| `bm25_tokenize_probe.py` / `.txt` | 分词链实测：中文整段不切分、标识符折叠与词干、40 字符上限、各类查询的命中与否 |
| `bm25_write_probe.py` / `.txt` | 写入路径：`insert` 写 `bm25`；含向量的全量更新重算；仅 payload 更新不重算 |
| `bm25_backfill_probe.py` / `.txt` | 隔离 Qdrant 回填：36/36、ID 与稠密向量与 payload 逐点不变、幂等、分段续跑一致 |
| `bm25_eval_probe.py` / `.txt` | 29 条查询的纯向量与混合对比（Recall@5 / MRR / 耗时），租户隔离、时间过滤、降级、图谱联动四项回归 |

复跑环境：Python 3.13 + `fastembed 0.10.0` + `qdrant-client 1.21.0`（本地目录模式）+ 嵌入服务
`qwen3-embedding:4b`（2048 维）。探针的 `--env-file` 读服务端 `.env` 的 `EMBEDDER_*` / `LLM_*`，
输出不含密钥；集合清点探针默认读 `QDRANT_*` 环境变量，只发读请求。

---

# 8. 验收标准对照

| 条款 | 落点 |
| --- | --- |
| AC-1 复核上游实现、复用已有能力、验证分词与新增/更新的稀疏向量、真实检索入口 | §2（`bm25_tokenize_probe.txt`、`bm25_write_probe.txt`）；真实入口为 `Memory.search`（`/search` 调用的同一函数），见 `bm25_eval_probe.txt` |
| AC-2 隔离 Qdrant 实测存量幂等回填、断点续跑，逐项核对 ID/正文/元数据/稠密向量不变，无需重新嵌入或重建图谱 | §3（`bm25_backfill_probe.txt`）；回填只发 `update_vectors` 且向量参数仅 `bm25` |
| AC-3 同一标注集对比 Recall@5 / MRR / 耗时，覆盖中文、类名、配置项、长编号、语义问法；租户隔离、时间过滤、降级、图谱联动有回归证据 | §4（`bm25_eval_probe.txt`） |
| AC-4 不重启线上、不执行正式库回填、不推送；列明上线与核查步骤；交付物只描述现状 | §5；本次只在本地目录 Qdrant 与只读清点上操作，正式集合未写入 |
