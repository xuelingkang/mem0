> **对象**：mem0 自托管仓库分支 `mem0/t_221ead7a-bm25` ｜ **基点**：`1291d4cd` ｜ **日期**：2026-12-30

# bm25-hybrid（mem0 自托管记忆：中文分词、BM25 混合召回与存量补齐）

本文记录自托管 mem0 检索里 BM25 关键词一路的现状：fastembed `Qdrant/bm25` 编码链在中文上的
行为、本仓库加在编码前的 jieba 切分与编码版本规则、上游已有的融合路径、存量回填入口、
三模式检索对比与回归读数，以及上线与回退步骤。

基线：`1291d4cd`（祖先 `376a7d94` 为同步上游后的提交）。实测证据在
`docs/design/bm25-hybrid-evidence/`，本文引用的每个读数都能在该目录的原始输出里找到。

---

# 1. 概况

## 1.1 背景

fastembed `Qdrant/bm25` 的分词链只按 `\w+` 切词，连续汉字会被当成一个词：文档里的
`线上容器重启后需要重新挂载数据卷` 是一个 token，查询 `重新挂载数据卷` 也是另一个 token，
两者没有交集。中文关键词因此拿不到词面分，整条 BM25 一路只对 ASCII 标识符生效。

正式集合 `memories_qwen3_4b` 有 `bm25` 稀疏向量槽位（`modifier=idf`，稠密向量 2048 维 Cosine），
但点上的稀疏向量全为空：只读清点 24,846 个点，带非空 `bm25` 的 0 个（`bm25_collection_probe.txt`，
点数随并发写入增长）。关键词一路在候选池里贡献 0 分，中文查询也没有词面命中可言。

## 1.2 目标

连续中文里的关键词实际参与召回：写入、更新、查询与存量回填共用同一套编码规则；旧编码写出的
点不会被新查询按另一套分词打分；技术标识符（配置项名、类名、提交号、任务编号）保持原有词面
行为；编码器或 jieba 不可用时退回纯向量。

## 1.3 范围

| 面 | 归属 | 本文的处理 |
| --- | --- | --- |
| 写入与检索融合（`Qdrant.insert`/`update`/`keyword_search`、`Memory.search`、`score_and_rank`） | 上游 mem0，随 2.2.1 同步进仓库 | §3 说明编码字段与版本过滤的接入点，不改融合公式 |
| 中文分词与编码版本（`mem0/utils/bm25_tokenization.py`、`Qdrant` 编码入口） | 本仓库新增 | §2 |
| 存量回填入口（`server/backfill_bm25.py`） | 本仓库新增 | §4 |
| 评测与回归（`docs/design/bm25-hybrid-evidence/`） | 本仓库 | §5 |
| 依赖与上线核查（`server/requirements.txt`、`pyproject.toml`） | 本仓库 | §6 |

---

# 2. 编码规则

## 2.1 模块与版本

`mem0/utils/bm25_tokenization.py` 是编码规则的唯一来源：

- `BM25_ENCODING_VERSION = 2`：编码版本号；写入、更新、回填写进点的 payload，查询用它过滤。
- `BM25_ENCODING_FIELD = "bm25_encoding"`、`BM25_SOURCE_HASH_FIELD = "bm25_source_hash"`：
  点上的两个字段，分别是编码版本与「生成该点稀疏向量时所用文本」的 md5。
- `prepare_bm25_text(text)`：编码前预处理；`source_hash(text)`：源文本摘要；
  `tokenizer_available()`：jieba 是否可用。

## 2.2 文本预处理

`prepare_bm25_text` 对文本里的每段连续汉字（U+3400–4DBF、U+4E00–9FFF、U+F900–FAFF）：

1. 交给 jieba 按精确模式切词；
2. 丢掉单个汉字与中文停用词表里的虚词、疑问词（什么/怎么/为什么/多少/哪个/期间/以后/需要/
   可以/负责 等，共 60 条）——这些词在问句与大量文档里都会出现，留着会让关键词一路给不相关
   文档加分；
3. 其余片段（ASCII 标识符、数字、标点、URL 等）原样保留，与汉字词之间以空格分隔，避免
   `\w+` 把「项」与紧随其后的标识符粘成一个 token。

结果再走 fastembed 原有链路：`remove_non_alphanumeric` → `SimpleTokenizer`（`\w+`）→
英文 Snowball 词干 → 40 字符上限 → 词频乘饱和项，token 用 `mmh3` 哈希成稀疏索引
（IDF 由 Qdrant 侧按 `modifier=idf` 施加）。中文词不受英文词干影响，技术标识符行为与切分前一致。

实测（`bm25_tokenize_probe.txt`，旧规则 = 直接把原文交给 fastembed，当前规则 = 先过
`prepare_bm25_text`）：

| 样例 | 旧规则 token | 当前规则 token | 查询命中 |
| --- | --- | --- | --- |
| `文档中心的另一套现行流程` | 整段 1 个 token（`文档中心的另一套现行流程`） | `文档 中心 一套 现行 流程`（「的」被滤掉，长串切成词） | 查询 `另一套现行流程` 旧规则无交集；当前规则命中 `一套 现行 流程` |
| `线上容器重启后需要重新挂载数据卷，否则历史库读取会失败。` | `线上容器重启后需要重新挂载数据卷` / `否则历史库读取会失败` | `线上 容器 重启 重新 挂载 数据 否则 历史 读取 失败`（后/需要/会/卷 被滤） | 查询 `重新挂载数据卷` 旧规则无交集；当前规则命中 `重新 挂载 数据` |
| `配置项 MEM0_DECAY_ENABLED 打开后 graph.endpoint 必须可达，检索衰减开关按时间折算。` | `配置项` `mem0_decay_enabled` `打开后` … `检索衰减开关按时间折算` | `配置 MEM0_DECAY_ENABLED 打开 graph endpoint 必须 检索 衰减 开关 时间 折算`（项/后/可达 等单字被滤） | 查询 `检索衰减开关` 旧规则无交集；当前规则命中 `检索 衰减 开关` |
| `commit 376a7d94…481fea 是本次基线` | 40 位提交号原样保留 | 同左（标识符不经 jieba） | 40 位提交号命中 |
| `镜像摘要 sha256:6f1c…5e6f70 与上传清单一致` | 64 位摘要超过 40 字符上限、入表前被丢弃 | 同左 | 查询侧 `query_nnz=0`，无命中 |

## 2.3 四条路径共用同一规则

| 路径 | 入口 | 编码调用 | 点上的编码字段 |
| --- | --- | --- | --- |
| 新增 | `Qdrant.insert` | 批量 `prepare_bm25_text` → `encoder.embed(prepared_texts)`；单条回退走 `_encode_bm25` | 稀疏向量写入时同时写 `bm25_encoding` / `bm25_source_hash` |
| 更新（含向量） | `Qdrant.update(vector, payload)` | `_encode_bm25`（与查询同一函数） | 同上，随新文本一起写 |
| 更新（仅 payload） | `Qdrant.update(payload)` | 不重算稀疏向量 | 字段保留旧值；源文本摘要与正文不一致，下一次回填按摘要差异重算 |
| 查询 | `Qdrant.keyword_search` | `_encode_bm25(query)`，与文档同一函数 | 查询过滤强制 `bm25_encoding == 当前版本` |
| 存量回填 | `server/backfill_bm25.py` | `_encode_batch` 里 `prepare_bm25_text` | 写入稀疏向量的同一 `batch_update_points` 请求里写两个字段 |

`_encode_bm25` 对编码结果为空（文本全是停用词）返回 `None`，不发空稀疏查询；`_get_bm25_encoder`
在加载 fastembed 之前先确认 `tokenizer_available()`（jieba 可导入），缺 jieba 时把编码器置为
不可用哨兵并警告一次，关键词一路退回纯向量。

## 2.4 版本混用守卫

- 写入路径与回填只写当前版本（2）的点；查询 `keyword_search` 把
  `FieldCondition(key="bm25_encoding", match=MatchValue(value=2))` 并入既有过滤条件
  （`_with_encoding_filter`，保留调用方的 must/should/must_not），旧版本或未回填的点不进
  关键词一路的打分。
- 回填把「已补齐」定义为三项同时成立（`point_is_current`）：`bm25` 非空、
  `bm25_encoding == 当前版本`、`bm25_source_hash == source_hash(当前编码文本)`。
  版本落后、正文已变或未回填的点都会被重算——旧版本索引因此不会与新索引混在同一集合里。
- 远端 Qdrant 的 `bm25_encoding` 建整数字段索引（`_create_filter_indexes` 里的 `integer_fields`），
  本地目录模式不支持 payload 索引，过滤走全量扫描。

`bm25_eval_probe.txt` 的 `version_isolation` 行：把旧规则（版本 1）写出的 74 点集合用当前版本
查询，`keyword_search` 返回 `[]`（`legacy_collection_coverage` 里 `current=0`、`stale=74`），
说明旧分词的稀疏向量不会被新查询按另一套规则打分。

---

# 3. 检索与融合（上游复用面）

`Memory.search`（`mem0/memory/main.py:2150`）→ `_search_vector_store`（同文件 `:2419`）：

1. 语义检索取 `max(top_k*4, 60)` 个候选；`keyword_search` 用同一套 `filters` 取同样多的候选，
   本仓库在其 `query_filter` 上追加编码版本条件；
2. 关键词原始分按查询词数取 sigmoid 参数（≤3 词 5.0/0.7，≤6 词 7.0/0.6，≤9 词 9.0/0.5，
   ≤15 词 10.0/0.5，其余 12.0/0.5）归一化到 [0,1]；
3. `score_and_rank` 做加性融合 `(semantic + bm25 + entity + graph) / max_possible`；有关键词
   信号时分母从 1.0 变 2.0；阈值先卡语义分；
4. 时间因子（decay）在图与关键词之后乘上，是乘子不是过滤。

HTTP 面的入口是 `POST /search`（`server/main.py:823`），它调的就是同一个 `Memory.search`；
异步面 `AsyncMemory._search_vector_store`（`:4231`）是同构实现。

关键词一路没有独立开关，出分由三件事决定：集合有 `bm25` 槽、编码器（fastembed + jieba）可用、
点上有当前编码版本的稀疏向量；三者缺一退回纯向量（§5.5）。

---

# 4. 存量回填（`server/backfill_bm25.py`）

## 4.1 入口

```
python /app/backfill_bm25.py status                     # 清点
python /app/backfill_bm25.py run --state-file /app/history/bm25_backfill_state.json
```

- `status` 输出 `points` / `with_bm25` / `current` / `stale` / `missing` / `without_text`：
  `current` 是按当前编码规则写好的点数；`stale` 是稀疏向量非空但版本落后或源文本摘要不符的
  点数；`missing = points - current` 是回填要处理的点；`without_text` 是两种检索文本都缺的点。
- `run` 只写 `bm25` 命名向量与两个编码字段；待编码文本的取法与写入路径同序
  （`text_lemmatized` → `data`）；编码复用 `Qdrant._get_bm25_encoder()`；编码失败、无 token
  分别计入 `encode_errors` / `skipped_no_tokens`，不中断整轮。
- 前置校验：集合不存在或无 `bm25` 槽 → 退出码 2（不新建集合）；编码器（含 jieba）不可用 →
  退出码 2。开关：`--path` 本地目录、`--host/--port` 服务端、`--batch-size`、`--max-points`
  （分段执行）、`--dry-run`、`--state-file`。

## 4.2 幂等与续跑

- `point_is_current` 成立的点跳过（`skipped_existing`），重复执行的写入数为 0。
- 状态文件每批落一次（`version` / `offset` / `stats`，先写临时文件再改名）；`offset` 是上一批
  完成后的 `next_page_offset`，重跑从该游标继续。状态文件损坏或版本不符按从头开始处理，
  已补齐的点自然被跳过。状态文件只在 `run` 且非 `--dry-run` 时写。

## 4.3 并发更新保护

写入前按点重读（`_write_backfilled`）：扫描之后正文被改写、点已被删或已被写入路径按当前规则
补齐（`point_is_current`）的条目整条跳过，计入 `skipped_changed`，不舍入旧正文的稀疏向量。
通过校验的条目在一个 `batch_update_points` 请求里同时提交 `UpdateVectorsOperation`
（`bm25`）与每点一个 `SetPayloadOperation`（`bm25_encoding` + `bm25_source_hash`）；请求体
经 `models.UpdateOperations(operations=...)` 复校验（单元测试）。

Qdrant 没有向量字段的 CAS：重读与写入之间存在窗口。落在窗口里的并发更新会在点上留下
「源文本摘要与正文不符」，下一轮回填按 `point_is_current` 的摘要条件重算，状态自愈。

## 4.4 实测（隔离 Qdrant，74 个点）

`bm25_backfill_probe.txt`：

| 场景 | 读数 |
| --- | --- |
| 回填前 | 74 点、`with_bm25=0`、`current=0`、`missing=74`；中文局部查询 `重新挂载数据卷` 的 `keyword_search` 返回 `[]` |
| 一次跑完（`--batch-size 8`） | `scanned=74` `encoded=74` `writes=10`（10 批，0.17 s）；`current=74` `stale=0` `missing=0`；ID、稠密向量、既有 payload 摘要与字段集合逐点不变（`changed` 全空）；`meta_bad=[]`；`keyword_search` 返回 5 条（`zh_deploy` / `zm_data` / `zm_cache` / `zm_cert` / `zm_backup`） |
| 再跑一次 | `encoded=0` `skipped_existing=74` `writes=0`；稀疏向量与编码字段逐点不变 |
| 分段续跑 | 第一段 `scanned=8` `encoded=8`，状态文件 `offset` 指向第 9 点；第二段 `scanned=66` `encoded=66`；最终 74/74，稀疏向量与一次跑完逐点相同 |
| 旧版本点 | 手工写入 `bm25_encoding=1` 的 1 点被重算：`bm25` 变化、版本升到 2、既有 payload 与稠密向量不变 |
| 并发更新 | 单批扫描后编码期间并发改写 1 点（写入路径补齐为版本 2）：该点被跳过（`skipped_changed=1`），正文、编码字段与稀疏向量保持并发写入的结果 |

---

# 5. 检索对比与回归

## 5.1 标注集与口径

`bm25_hybrid_corpus.py` 定义了 74 条语料（71 条属 `eval_tenant_a`，3 条属 `eval_tenant_b`）与
45 条查询：

- 原 29 条沿用上一轮标注：配置项 6、类名 5、长编号 5、中文 5、语义问法 8；
- 新增 16 条：中文局部 9（同级模板换一个中文词，或长正文埋答案、短近义条目做干扰）、混合词 3
  （`bm25` 标识符 + 中文术语，区分点在中文短语）、近似干扰 4（目标与干扰项同模板换词）。

三份同源集合用同一批稠密向量与 payload、同一批查询、`top_k=5`、同一租户过滤，走 `Memory.search`：

- `vector_only`：点只有稠密向量，编码器哨兵态（存量形态）；
- `bm25_v1`：回填把 `prepare_bm25_text` 换回恒等函数、版本设为 1（旧分词规则）写出的稀疏向量；
- `bm25_v2`：回填用当前规则写出的稀疏向量。

每条查询连跑 3 次取中位数耗时，并直接调 `keyword_search` 记录关键词一路自己的名次。

## 5.2 结果

`bm25_eval_probe.txt`：

| 模式 | Recall@5 | MRR | 中位耗时 (ms) | 有 BM25 信号的查询 | 关键词一路 top5 / rank1 |
| --- | --- | --- | --- | --- | --- |
| 纯向量 | 0.889 | 0.844 | 88.43 | 0 | 0 / 0 |
| 原 BM25 | 0.889 | 0.844 | 89.55 | 22 | 21 / 16 |
| 新 BM25 | 0.978 | 0.916 | 90.16 | 44 | 42 / 38 |

按类别（Recall@5 / MRR）：

| 类别 | n | 纯向量 | 原 BM25 | 新 BM25 |
| --- | --- | --- | --- | --- |
| 配置项 | 6 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 类名 | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 长编号 | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 中文 | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 语义问法 | 8 | 1.000 / 0.812 | 1.000 / 0.812 | 0.875 / 0.650 |
| 中文局部 | 9 | 0.444 / 0.389 | 0.444 / 0.389 | 1.000 / 0.889 |
| 混合词 | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 近似干扰 | 4 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 合计 | 45 | 0.889 / 0.844 | 0.889 / 0.844 | 0.978 / 0.916 |

排序变化（`rank_changes`，未进 top5 记作缺失）：

- 新 BM25 对纯向量：改善 5 条、退化 2 条、不变 38 条；对原 BM25 同样 5 / 2 / 38；
  原 BM25 对纯向量 0 / 0 / 45（旧分词在中文查询上无信号，结果与纯向量逐条相同）。
- 改善的 5 条都在中文局部：`q_zh_gray_wait` 缺失→2、`q_zh_gray_observe` 缺失→1、
  `q_zh_rollback_case` 缺失→1、`q_zh_rollback_log` 缺失→1、`q_zh_escalate_repeat` 缺失→1。
  这 5 条纯向量都排不进 top5，新 BM25 让它们进榜，是实打实的排名收益。
- 关键词一路独立命中（纯中文、不靠语义）：中文局部 9 条查询的关键词名次 8 条第 1、1 条第 2；
  中文 5 条全部第 1；混合词 3 条全部第 1；近似干扰 4 条全部第 1。原 BM25 在中文局部 0/9、
  中文 1/5（含 `amt_pre_pay_id` 的那条）、混合词 2/3、近似干扰 2/4 有命中，纯中文查询的
  词面交集基本不存在。

## 5.3 退化排查

新 BM25 引入 2 条退化，都在语义问法（8 条中的 2 条）：

| 查询 | 目标 | 纯向量名次 | 新 BM25 名次 | 新 top1 |
| --- | --- | --- | --- | --- |
| `q_sem_backfill`（为什么要给老数据补向量） | `sem_why_backfill` | 2 | 缺失 | `zh_deploy`（bm25 0.877） |
| `q_sem_schedule`（定时聚簇任务到点才跑起来） | `cls_dreamscheduler` | 1 | 5 | `cfg_dream`（bm25 1.000） |

两条都与编码错误无关，是上游融合在中文多词查询上的固有取舍：

- `q_sem_backfill` 的查询词是 `数据` `向量`：目标正文只有 `向量`（`稀疏向量`），`zh_deploy` 等
  正文只有 `数据`；两份正文的 BM25 原始分接近（7.8 上下），sigmoid 归一化后都在 0.87 左右，
  目标语义分 0.666 与 `zh_deploy` 的 0.529 只差 0.137，而 BM25 归一化差不到 0.2，融合后目标
  被挤出 top5。`q_sem_schedule` 同理：`cfg_dream` 正文含 `聚簇`、`任务`，关键词一路给满分
  1.0，目标正文没有这两个词面，只靠语义 0.61 排到第 5。
- 两条的目标都进了候选池；退化来自 `(semantic + bm25) / max_possible` 的等权加法与上游 sigmoid
  参数（长度 ≤3 词时中点 5.0、斜率 0.7，单字/双字常用词的 BM25 原始分约 6–8，归一化后
  0.65–0.9）。停用词与单字过滤削掉「要/期间/为什么/负责」这类虚词与泛化动词，剩下的都是
  实词命中。
- 本仓库不修改上游融合公式与参数，因为改权重会牵动英文查询已有的打分行为，超出分词这一层
  的改动面。上线核查里把「语义问法类别 Recall@5 不低于纯向量」列为回退触发条件之一（§6.4）。

## 5.4 新增/更新路径与写出字段

`write_path` 行（隔离集合，真实 `Qdrant.insert` / `Qdrant.update`）：

- 新增一条中文正文：点带 `bm25`（非空）、`bm25_encoding=2`、源文本摘要匹配；`重新挂载数据卷`
  关键词名次 1；
- 含向量全量更新为新正文：版本仍为 2、摘要与新正文匹配、正文已更新；旧正文查询与
  新正文查询的关键词名次都为 1（命中同一点，旧正文词面在稀疏向量里已被替换）。

## 5.5 回归四项与附加核验（v2 集合）

| 项 | 做法 | 读数 |
| --- | --- | --- |
| 租户隔离 | 两租户共用标识符（`MEM0_DECAY_ENABLED`、`SearchRequest`、`t_4ec095eb`） | `tenant_a` 查询 top10 全属 A、`tenant_b` 全属 B；有 BM25 分的只有 A 的 `cfg_decay`/`time_new`/`cfg_telemetry`/`cfg_graph`/`cfg_dream`；`a_leaks_b=false`、`b_leaks_a=false` |
| 时间过滤 | 同一标识符的旧结论 `valid_at=2026-01-02 / invalid_at=2026-03-01` 与现行结论 `valid_at=2026-03-01` | 默认读只给现行；`as_of=2026-02-01` 只给旧结论；`as_of=2026-04-01` 只给现行；`include_invalidated=true` 两条都给；四种口径两模式逐项相同 |
| 降级 | (a) 编码器哨兵态；(b) 集合无 `bm25` 槽；(c) 稀疏查询抛错；(d) jieba 不可用 | 四种情况结果 id 与纯向量逐条相同；编码器不可用时 `bm25_score` 全 0、`max_possible_score=1.0`；jieba 不可用时 `keyword_search` 返回 `None` |
| 图谱联动 | 打开 `graph` 段，图检索返回指向 `cfg_decay` 的事实 | `graph_boost=0.5`、`graph_facts=1`、`graph_status=ok` 两模式相同；混合侧另有 `bm25_score≈1.0`，`max_possible_score` 1.5 → 2.5 |

存储侧耗时（中位，5 次）：稠密检索 2.788 ms（纯向量）/ 2.789 ms（混合），关键词检索
0.002 ms（编码器哨兵）/ 2.025 ms（混合，含 jieba 切词 + fastembed 编码 + Qdrant 稀疏查询）；
`Memory.search` 的耗时差别（88.43 / 89.55 / 90.16 ms）里嵌入请求占大头，中位数差异在运行波动内。

---

# 6. 依赖、上线与核查

## 6.1 依赖与资源

- `server/requirements.txt`：`fastembed>=0.3.1`、`jieba>=0.42.1`；`pyproject.toml` 的 `extras`
  组同样加 `jieba>=0.42.1`（SDK 不在核心依赖里声明）。
- jieba 是纯 Python 的离线分词库，自带词典，无模型下载；首次切词时构建前缀词典约 0.3 s（进程
  内一次），单次 74 点编码（10 批，含 fastembed 编码与 Qdrant 写回）0.17 s（本地目录模式）。
- `Qdrant/bm25` 权重为空，首次编码从 HuggingFace 取模型快照到 `FASTEMBED_CACHE_PATH`
  （未设时是 `/tmp/fastembed_cache`，容器重建即丢）；未预热时编码器不可用，回填以退出码 2 拒绝
  执行，不会写出半套数据。预热命令：

  ```
  docker exec <mem0 容器> python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"
  ```

## 6.2 上线步骤（本次未执行）

1. 重建 mem0 镜像（`server/requirements.txt` 增 `jieba`），或先在不重启检索服务的前提下把
   `jieba` 装进容器做验证；
2. 预热模型缓存并固定 `FASTEMBED_CACHE_PATH`；
3. 记基线：`python /app/backfill_bm25.py status`（预期 `current=0`、`missing=points`）；
4. 回填：`python /app/backfill_bm25.py run --state-file /app/history/bm25_backfill_state.json`
   （中断后同一条命令续跑；旧版本或摘要不符的点被重算，新增点由写入路径自己带稀疏向量）；
5. 复核：`status` 的 `current` 与 `points` 同步上升、`stale=0`、`without_text=0`。

## 6.3 核查步骤

- 覆盖：`status` — `current == points`（并发写入期间允许只剩新增点，新增点由写入路径带版本）。
- 检索：取一条中文局部查询（如 `重新挂载数据卷`）走 `/search`，`explain=true` 看
  `score_details.bm25_score > 0` 与 `max_possible_score=2.0`；标识符查询（`MEM0_DECAY_ENABLED`）
  仍给分。
- 不动既有数据：回填前后各取一次 `points/scroll`（`with_payload=true, with_vectors=["bm25",""]`）
  快照，比 ID、稠密向量与既有 payload 字段的摘要（只多 `bm25_encoding`、`bm25_source_hash` 两键）。
- 降级：移除 jieba 或换回无 `bm25` 槽的集合时，`bm25_score` 全 0、`max_possible_score=1.0`，
  结果与纯向量逐条相同。

## 6.4 回退

回填只加 `bm25` 命名向量与两个编码字段，回退有两种粒度：

- 只停关键词一路：卸载/不安装 jieba（编码器不可用 → 纯向量），旧镜像也认不出新字段；
- 彻底清掉稀疏向量（不影响稠密向量、正文与既有 payload 字段）：

```python
client.delete_vectors(collection_name, vectors=["bm25"],
                      points=FilterSelector(filter=Filter(must=[FieldCondition(key="user_id", match=MatchValue(value="…"))])))
```

回退触发条件（上线核查时逐条判）：

1. 中文局部/中文类别 Recall@5 没有高于纯向量基线，或 29 条原查询里有查询掉出 top5；
2. 语义问法类别 Recall@5 低于纯向量基线（本地实测 v2 该类为 0.875，纯向量为 1.000）；
3. `/search` 中位耗时增量超过 20% 或 `keyword_search` 存储侧 p50 超过 20 ms；
4. 集合 `status` 的 `stale` 长期不为 0（存在版本/摘要不一致的点）或回填期间出现 `encode_errors`。

---

# 7. 各文件改动点

| 文件 | 改动 |
| --- | --- |
| `mem0/utils/bm25_tokenization.py` | 新增：`prepare_bm25_text`（jieba 切分 + 停用词与单字过滤）、`source_hash`、`tokenizer_available`、版本与字段常量 |
| `mem0/vector_stores/qdrant.py` | 编码入口接入 `prepare_bm25_text`；`insert`/`update` 写编码字段；`keyword_search` 加版本过滤；编码器装配要求 jieba；`bm25_encoding` 整数字段索引 |
| `server/backfill_bm25.py` | 版本与摘要判定（`point_is_current`）、旧版本/旧正文重算、写入前重读守卫（`skipped_changed`）、单请求写入向量与编码字段、`status` 覆盖字段扩展 |
| `server/requirements.txt`、`pyproject.toml` | 声明 `jieba>=0.42.1` |
| `tests/test_bm25_tokenization.py` | 新增：切词、局部短语交集、标识符保留、相邻词边界、纯 ASCII、摘要、jieba 缺失 |
| `tests/test_bm25_backfill.py` | 更新：编码字段、中文切词、旧版本重算、摘要不符重算、并发更新跳过、`UpdateOperations` 校验 |
| `tests/vector_stores/test_qdrant.py` | 新增：写入编码字段、查询版本过滤（带/不带过滤）、jieba 缺失降级 |
| `docs/design/bm25-hybrid.md` | 本文 |
| `docs/design/bm25-hybrid-evidence/` | 标注集扩展为 74 语料 / 45 查询；探针与原始输出刷新（分词、写入、回填、评测、集合只读清点） |
| `patches/mem0-local.patch` | 刷新（本地提交区间原样落盘） |

---

# 8. 实测证据

| 文件 | 结论 |
| --- | --- |
| `bm25_collection_probe.py` / `.txt` | 正式集合槽位配置与覆盖：24,846 点、`bm25` 槽 `modifier=idf`、`with_bm25=0`（只读清点，上一轮采集） |
| `bm25_tokenize_probe.py` / `.txt` | 旧规则中文整段不切分；当前规则切词并滤停用词/单字，局部中文查询有交集；标识符与 40 位提交号保留 |
| `bm25_write_probe.py` / `.txt` | 写入带版本与源文本摘要；中文局部与标识符命中；含向量更新重算；仅 payload 更新后摘要与正文不一致 |
| `bm25_backfill_probe.py` / `.txt` | 隔离 Qdrant 回填 74/74、既有字段与稠密向量逐点不变、幂等、分段续跑一致、旧版本重算、并发更新跳过 |
| `bm25_eval_probe.py` / `.txt` | 45 条查询三模式 Recall@5 / MRR / 耗时 / 排序变化；关键词一路独立名次；版本混用守卫；写入路径；四项回归 |

复跑环境：Python 3.13 + `fastembed 0.10.0` + `qdrant-client 1.21.0` + `jieba 0.42.1`（本地目录模式）
+ 嵌入服务 `qwen3-embedding:4b`（2048 维）。探针的 `--env-file` 读服务端 `.env` 的 `EMBEDDER_*` /
`LLM_*`，输出不含密钥；集合清点探针默认读 `QDRANT_*` 环境变量，只发读请求。

---

# 9. 验收标准对照

| 条款 | 落点 |
| --- | --- |
| AC-1 成熟中文分词；新增/更新/查询/回填同一编码规则；避免版本混用；保留标识符与纯向量降级 | §2（`bm25_tokenize_probe.txt`、`bm25_write_probe.txt`、`version_isolation` 行）；降级见 §5.5 与单元测试 `test_missing_jieba_disables_bm25_encoder` |
| AC-2 复用原 29 问并补中文局部/混合词/近似干扰；实测真实搜索入口；对比三模式 Recall@5 / MRR / 耗时 / 排序变化；证明纯中文关键词独立命中；排查退化 | §5.1–5.3（`bm25_eval_probe.txt` 的 `summary` / `rank_changes` / `per_query`）；退化 2 条与根因见 §5.3 |
| AC-3 隔离 Qdrant 实测断点、幂等、并发更新保护、过滤、正文/稠密向量不变；报告测试计数、依赖、资源与回滚条件；核对仓库与证据、无敏感信息 | §4（`bm25_backfill_probe.txt`）；§5.5 租户/时间过滤；§6.1 依赖与资源、§6.4 回退条件；测试计数见 §10 |
| AC-4 注释与文档只描述现状；不推送、不操作正式库、不重启服务、不付费调用 | 全文；本次仅在本地目录 Qdrant 与隔离语料上操作，嵌入走内网自托管服务 |

---

# 10. 测试计数与运行记录

| 套件 | 命令 | 结果 |
| --- | --- | --- |
| 新增/更新用例 | `pytest tests/test_bm25_tokenization.py tests/test_bm25_backfill.py` | 26 passed |
| 含评分与 Qdrant 用例 | `pytest tests/utils/test_scoring.py tests/test_bm25_tokenization.py tests/test_bm25_backfill.py` | 50 passed |
| Qdrant 存储套件 | `pytest tests/vector_stores/test_qdrant.py`（本仓库已知基线失败 1 项：`test_reset_clears_points_on_local_qdrant`，与本次改动无关，基线树同样失败） | 109 passed / 1 failed |
| 内存核心套件 | `pytest tests/test_memory.py`（本仓库已知基线失败 3 项：langchain procedural 相关，基线树同样失败） | 59 passed / 3 failed |
| 静态检查 | `ruff check mem0 server/backfill_bm25.py tests/... docs/design/bm25-hybrid-evidence/*.py` | All checks passed |
