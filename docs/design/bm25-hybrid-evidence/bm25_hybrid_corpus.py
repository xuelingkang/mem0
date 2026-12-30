#!/usr/bin/env python3
"""BM25 混合检索评测的标注集：语料、标注查询与 payload 构造。

同一份标注集同时供 `bm25_backfill_probe.py`（回填前后的点核对）与 `bm25_eval_probe.py`
（纯向量与混合的检索对比）使用，保证两条证据跑在同一批点上。

语料按设计覆盖八类查询：配置项、类名、长编号、中文、语义问法，以及中文局部命中、
混合词与近似干扰。每条查询只标一个目标点，目标点是人工按语义唯一确定的那一条；
同类里另有若干近邻点作为干扰项（同模板换标识符或换一个中文词），用来区分
「向量就近」与「精确词面命中」。
"""

from __future__ import annotations

import hashlib

from mem0.utils.lemmatization import lemmatize_for_bm25

TENANT_A = "eval_tenant_a"
TENANT_B = "eval_tenant_b"

# created_at / valid_at / invalid_at 走 ISO 8601（UTC）；None 表示该字段不写。
CORPUS = [
    # —— 配置项：同一句式换标识符，词面命中与向量就近在这里分岔 ——
    {
        "key": "cfg_decay",
        "data": "配置项 MEM0_DECAY_ENABLED 控制检索衰减开关：打开后按 Ebbinghaus 曲线对候选折算时间因子。",
        "created_at": "2026-01-05T00:00:00+00:00",
    },
    {
        "key": "cfg_graph",
        "data": "配置项 MEM0_GRAPH_ENABLED 控制图谱联动开关：打开后检索会向图桥取事实并折算加分。",
        "created_at": "2026-01-05T01:00:00+00:00",
    },
    {
        "key": "cfg_dream",
        "data": "配置项 DREAM_ENABLED 控制 Dream 周期任务：打开后调度线程按 interval 聚簇并产出观察条目。",
        "created_at": "2026-01-05T02:00:00+00:00",
    },
    {
        "key": "cfg_telemetry",
        "data": "配置项 MEM0_TELEMETRY 控制匿名遥测上报，置 false 时初始化与检索都不发事件。",
        "created_at": "2026-01-05T03:00:00+00:00",
    },
    {
        "key": "cfg_structured",
        "data": "配置项 LLM_STRUCTURED_OUTPUT_MODE 选择抽取管道的结构化输出模式，默认走网关原生 json_schema。",
        "created_at": "2026-01-05T04:00:00+00:00",
    },
    {
        "key": "cfg_timeout",
        "data": "配置项 MEM0_GRAPH_REQUEST_TIMEOUT_SECONDS 决定图桥请求超时，默认 120 秒。",
        "created_at": "2026-01-05T05:00:00+00:00",
    },
    # —— 类名 ——
    {
        "key": "cls_backfill",
        "data": "QdrantBackfill 负责把存量点的 bm25 稀疏向量补齐，写入只走 update_vectors。",
        "created_at": "2026-01-06T00:00:00+00:00",
    },
    {
        "key": "cls_searchrequest",
        "data": "SearchRequest 是 POST /search 的请求体，top_k 与 threshold 都可以省略。",
        "created_at": "2026-01-06T01:00:00+00:00",
    },
    {
        "key": "cls_graphclient",
        "data": "GraphBridgeClient 复用一条连接池，检索路径与派发路径共用它。",
        "created_at": "2026-01-06T02:00:00+00:00",
    },
    {
        "key": "cls_dreamscheduler",
        "data": "DreamScheduler 在 lifespan 里启动周期线程，interval 到点才真正执行。",
        "created_at": "2026-01-06T03:00:00+00:00",
    },
    {
        "key": "cls_memoryconfig",
        "data": "MemoryConfig 聚合 vector_store、llm、embedder、decay、dream、graph 六个配置段。",
        "created_at": "2026-01-06T04:00:00+00:00",
    },
    # —— 长编号 ——
    {
        "key": "id_commit",
        "data": "基线提交 376a7d94760a1d3d2267480b813ffda34c481fea 已通过独立核验，卡分支以它为祖先。",
        "created_at": "2026-01-07T00:00:00+00:00",
    },
    {
        "key": "id_task",
        "data": "任务卡 t_4ec095eb 要求启用 BM25 混合召回并补齐存量稀疏向量。",
        "created_at": "2026-01-07T01:00:00+00:00",
    },
    {
        "key": "id_branch",
        "data": "卡分支 mem0/t_4ec095eb-bm25 基于核验后的图记忆提交。",
        "created_at": "2026-01-07T02:00:00+00:00",
    },
    {
        "key": "id_image",
        "data": "镜像摘要 sha256:6f1c2a9b4d8e7f30a5c6b1d2e3f405162738495a6b7c8d9e0f1a2b3c4d5e6f70 对应的服务器尚未重启。",
        "created_at": "2026-01-07T03:00:00+00:00",
    },
    {
        "key": "id_mount",
        "data": "卷挂载路径在仓库 .worktrees 目录下，按任务编号建子目录。",
        "created_at": "2026-01-07T04:00:00+00:00",
    },
    # —— 中文叙述 ——
    {
        "key": "zh_deploy",
        "data": "线上容器重启后需要重新挂载数据卷，否则历史库读取会失败。",
        "created_at": "2026-01-08T00:00:00+00:00",
    },
    {
        "key": "zh_cost",
        "data": "按量付费的预下单接口会返回 amt_pre_pay_id，后续步骤都依赖这个编号。",
        "created_at": "2026-01-08T01:00:00+00:00",
    },
    {
        "key": "zh_meeting",
        "data": "周三的评审会上确认了发布窗口，值守人暂定由运维承担。",
        "created_at": "2026-01-08T02:00:00+00:00",
    },
    {
        "key": "zh_decay_note",
        "data": "衰减把长期未访问的记忆分数按时间压低，但不会删除记录。",
        "created_at": "2026-01-08T03:00:00+00:00",
    },
    {
        "key": "zh_parser",
        "data": "解析器遇到未知字段时会保留原始 JSON，并把告警写进请求日志。",
        "created_at": "2026-01-08T04:00:00+00:00",
    },
    # —— 语义问法的落点 ——
    {
        "key": "sem_hybrid",
        "data": "混合检索把语义分与关键词分相加后除以可用信号数，再乘时间因子。",
        "created_at": "2026-01-09T00:00:00+00:00",
    },
    {
        "key": "sem_why_backfill",
        "data": "存量记忆缺少稀疏向量时关键词一路拿不到候选，补写之后混合召回才生效。",
        "created_at": "2026-01-09T01:00:00+00:00",
    },
    # —— 干扰项：与上面各类无标注关联 ——
    {
        "key": "filler_1",
        "data": "服务启动时会预热连接池，冷启动的第一个请求会稍慢一些。",
        "created_at": "2026-01-10T00:00:00+00:00",
    },
    {
        "key": "filler_2",
        "data": "日志按天切分，保留 30 天后自动清理。",
        "created_at": "2026-01-10T01:00:00+00:00",
    },
    {
        "key": "filler_3",
        "data": "向量库的集合维度与嵌入模型一致，换模型需要重建集合。",
        "created_at": "2026-01-10T02:00:00+00:00",
    },
    {
        "key": "filler_4",
        "data": "请求日志记录了查询文本、返回条数与耗时。",
        "created_at": "2026-01-10T03:00:00+00:00",
    },
    {
        "key": "filler_5",
        "data": "管理面接口用独立的鉴权头，与业务面的密钥分开。",
        "created_at": "2026-01-10T04:00:00+00:00",
    },
    {
        "key": "filler_6",
        "data": "数据导出按游标翻页，游标取上一页最后一行的创建时间。",
        "created_at": "2026-01-10T05:00:00+00:00",
    },
    {
        "key": "filler_7",
        "data": "备份文件放在单独的目录，不与运行数据混在一起。",
        "created_at": "2026-01-10T06:00:00+00:00",
    },
    {
        "key": "filler_8",
        "data": "指标上报走异步队列，队列满时丢弃最旧的样本。",
        "created_at": "2026-01-10T07:00:00+00:00",
    },
    # —— 时间过滤：同一标识符的旧结论已失效 ——
    {
        "key": "time_old",
        "data": "配置项 MEM0_DECAY_ENABLED 的旧结论：只在导出时生效。",
        "created_at": "2026-01-02T00:00:00+00:00",
        "valid_at": "2026-01-02T00:00:00+00:00",
        "invalid_at": "2026-03-01T00:00:00+00:00",
    },
    {
        "key": "time_new",
        "data": "配置项 MEM0_DECAY_ENABLED 的现行结论：检索读路径按时间因子折算候选分。",
        "created_at": "2026-03-01T00:00:00+00:00",
        "valid_at": "2026-03-01T00:00:00+00:00",
    },
    # —— 另一租户：同标识符，隔离用 ——
    {
        "key": "b_decay",
        "data": "配置项 MEM0_DECAY_ENABLED 在另一个租户下也出现，用于隔离验证。",
        "created_at": "2026-01-11T00:00:00+00:00",
        "user_id": TENANT_B,
    },
    {
        "key": "b_searchrequest",
        "data": "SearchRequest 在另一个租户的请求体里也出现过。",
        "created_at": "2026-01-11T01:00:00+00:00",
        "user_id": TENANT_B,
    },
    {
        "key": "b_task",
        "data": "任务卡 t_4ec095eb 属于另一个租户的副本。",
        "created_at": "2026-01-11T02:00:00+00:00",
        "user_id": TENANT_B,
    },
    # —— 中文局部命中与近似干扰：同模板换一个中文词，近邻点互为干扰项 ——
    {
        "key": "zm_data",
        "data": "巡检记录：容器重启后要重新挂载数据卷，否则历史库读取会失败。",
        "created_at": "2026-01-12T00:00:00+00:00",
    },
    {
        "key": "zm_log",
        "data": "巡检记录：容器重启后要重新挂载日志卷，否则历史日志读取会失败。",
        "created_at": "2026-01-12T01:00:00+00:00",
    },
    {
        "key": "zm_cert",
        "data": "巡检记录：容器重启后要重新挂载证书卷，否则 TLS 握手会失败。",
        "created_at": "2026-01-12T02:00:00+00:00",
    },
    {
        "key": "zm_backup",
        "data": "巡检记录：容器重启后要重新挂载备份卷，否则归档任务会失败。",
        "created_at": "2026-01-12T03:00:00+00:00",
    },
    {
        "key": "zm_cache",
        "data": "巡检记录：容器重启后要重新挂载缓存卷，否则命中率会下降。",
        "created_at": "2026-01-12T04:00:00+00:00",
    },
    # —— 中文局部命中：内部代号只出现在各自的长正文里，其余句式完全同形 ——
    {
        "key": "code_qingluan",
        "data": "发布流程补充说明：本次变更的评审结论写在会议纪要里，值班同学负责在窗口期内盯盘，窗口结束后由值班同学复核指标并登记结果。该批次的内部代号是青鸾，发布完成后要在变更单里回填实际执行时间，并把纪要抄送给相关负责人存档。",
        "created_at": "2026-01-13T00:00:00+00:00",
    },
    {
        "key": "code_chixiao",
        "data": "发布流程补充说明：本次变更的评审结论写在会议纪要里，值班同学负责在窗口期内盯盘，窗口结束后由值班同学复核指标并登记结果。该批次的内部代号是赤霄，发布完成后要在变更单里回填实际执行时间，并把纪要抄送给相关负责人存档。",
        "created_at": "2026-01-13T01:00:00+00:00",
    },
    {
        "key": "code_baize",
        "data": "发布流程补充说明：本次变更的评审结论写在会议纪要里，值班同学负责在窗口期内盯盘，窗口结束后由值班同学复核指标并登记结果。该批次的内部代号是白泽，发布完成后要在变更单里回填实际执行时间，并把纪要抄送给相关负责人存档。",
        "created_at": "2026-01-13T02:00:00+00:00",
    },
    {
        "key": "code_xuanwu",
        "data": "发布流程补充说明：本次变更的评审结论写在会议纪要里，值班同学负责在窗口期内盯盘，窗口结束后由值班同学复核指标并登记结果。该批次的内部代号是玄武，发布完成后要在变更单里回填实际执行时间，并把纪要抄送给相关负责人存档。",
        "created_at": "2026-01-13T03:00:00+00:00",
    },
    {
        "key": "code_zhulong",
        "data": "发布流程补充说明：本次变更的评审结论写在会议纪要里，值班同学负责在窗口期内盯盘，窗口结束后由值班同学复核指标并登记结果。该批次的内部代号是烛龙，发布完成后要在变更单里回填实际执行时间，并把纪要抄送给相关负责人存档。",
        "created_at": "2026-01-13T04:00:00+00:00",
    },
    {
        "key": "code_qilin",
        "data": "发布流程补充说明：本次变更的评审结论写在会议纪要里，值班同学负责在窗口期内盯盘，窗口结束后由值班同学复核指标并登记结果。该批次的内部代号是麒麟，发布完成后要在变更单里回填实际执行时间，并把纪要抄送给相关负责人存档。",
        "created_at": "2026-01-13T05:00:00+00:00",
    },
    # —— 混合词：标识符与中文术语同现，中文短语是区分点 ——
    {
        "key": "mix_sigmoid",
        "data": "检索说明：bm25 稀疏向量在融合前按 sigmoid 折算成零点到一之间的分值。",
        "created_at": "2026-01-14T00:00:00+00:00",
    },
    {
        "key": "mix_idf",
        "data": "检索说明：bm25 稀疏向量按 IDF 加权，命中罕见词时权重更高。",
        "created_at": "2026-01-14T01:00:00+00:00",
    },
    {
        "key": "mix_slot",
        "data": "检索说明：bm25 稀疏向量与稠密向量分槽存储，各自维护维度与索引。",
        "created_at": "2026-01-14T02:00:00+00:00",
    },
    {
        "key": "mix_dim",
        "data": "检索说明：bm25 稀疏向量只记录命中词的位置与权重，不保存浮点向量。",
        "created_at": "2026-01-14T03:00:00+00:00",
    },
    # —— 中文局部命中：长正文里埋着答案，干扰项是短而高度切题的近义条目 ——
    {
        "key": "gray_long",
        "data": "发布操作手册：变更开始前先在预演环境演练一遍，确认依赖服务都已就绪；灰度发布前要等监控窗口满十五分钟，确认错误率为零后再继续推进到全量；全量完成后保留观察期，随时准备回退。",
        "created_at": "2026-01-15T00:00:00+00:00",
    },
    {
        "key": "gray_d1",
        "data": "灰度发布是把流量逐步切到新版本，观察稳定性后再全量。",
        "created_at": "2026-01-15T01:00:00+00:00",
    },
    {
        "key": "gray_d2",
        "data": "灰度发布期间要看监控指标，异常时立即停止推进。",
        "created_at": "2026-01-15T02:00:00+00:00",
    },
    {
        "key": "gray_d3",
        "data": "灰度发布按批次放量，每批观察一段时间。",
        "created_at": "2026-01-15T03:00:00+00:00",
    },
    {
        "key": "gray_d4",
        "data": "灰度发布前要准备好回滚脚本，出问题一键回退。",
        "created_at": "2026-01-15T04:00:00+00:00",
    },
    {
        "key": "gray_d5",
        "data": "灰度发布结束后清理旧版本流量，保留日志备查。",
        "created_at": "2026-01-15T05:00:00+00:00",
    },
    {
        "key": "gray_d6",
        "data": "灰度发布前要和测试同学对齐验收清单。",
        "created_at": "2026-01-15T06:00:00+00:00",
    },
    {
        "key": "gray_d7",
        "data": "灰度发布期间禁止同时做数据库迁移。",
        "created_at": "2026-01-15T07:00:00+00:00",
    },
    {
        "key": "gray_d8",
        "data": "灰度发布的入口流量按租户白名单放行。",
        "created_at": "2026-01-15T08:00:00+00:00",
    },
    # —— 中文局部命中：长正文里的判定条件，干扰项都是短而切题的一般说明 ——
    {
        "key": "rollback_long",
        "data": "变更收尾清单：变更结束后核对监控面板与日志；如果五分钟内出现连续错误或者主备切换，就立即执行回滚并通知值班经理；回滚后保留现场并登记复盘单。",
        "created_at": "2026-01-16T00:00:00+00:00",
    },
    {
        "key": "rollback_d1",
        "data": "回滚就是把版本退回到上一个稳定标签。",
        "created_at": "2026-01-16T01:00:00+00:00",
    },
    {
        "key": "rollback_d2",
        "data": "回滚前要确认数据库迁移是否可逆。",
        "created_at": "2026-01-16T02:00:00+00:00",
    },
    {
        "key": "rollback_d3",
        "data": "回滚脚本放在独立仓库，按发布单号取用。",
        "created_at": "2026-01-16T03:00:00+00:00",
    },
    {
        "key": "rollback_d4",
        "data": "回滚完成后要通知测试同学回归主流程。",
        "created_at": "2026-01-16T04:00:00+00:00",
    },
    {
        "key": "rollback_d5",
        "data": "回滚期间暂停自动扩缩容，避免副本反复。",
        "created_at": "2026-01-16T05:00:00+00:00",
    },
    {
        "key": "rollback_d6",
        "data": "回滚后要清理灰度流量与临时配置。",
        "created_at": "2026-01-16T06:00:00+00:00",
    },
    {
        "key": "escalate_long",
        "data": "值班手册：告警分级的判定标准写在值班手册附录里；如果同一告警在十分钟内重复三次以上，就升级为二级响应并呼叫值班经理；升级后要在群里同步处置进展。",
        "created_at": "2026-01-17T00:00:00+00:00",
    },
    {
        "key": "escalate_d1",
        "data": "告警通知走值班群，值班同学收到后要应答。",
        "created_at": "2026-01-17T01:00:00+00:00",
    },
    {
        "key": "escalate_d2",
        "data": "告警静默窗口内不重复发送通知。",
        "created_at": "2026-01-17T02:00:00+00:00",
    },
    {
        "key": "escalate_d3",
        "data": "告警值班表按月轮换，节假日前更新。",
        "created_at": "2026-01-17T03:00:00+00:00",
    },
    {
        "key": "escalate_d4",
        "data": "告警恢复后要关闭对应的事件单。",
        "created_at": "2026-01-17T04:00:00+00:00",
    },
    {
        "key": "escalate_d5",
        "data": "告警指标按服务维度打标签，便于筛选。",
        "created_at": "2026-01-17T05:00:00+00:00",
    },
    {
        "key": "escalate_d6",
        "data": "告警升级后由值班经理接手指挥。",
        "created_at": "2026-01-17T06:00:00+00:00",
    },
]

# 类别只用于分桶汇报；target 是唯一命中的目标点 key。
QUERIES = [
    {"key": "q_cfg_decay", "category": "配置项", "query": "MEM0_DECAY_ENABLED 控制什么", "target": "cfg_decay"},
    {"key": "q_cfg_graph", "category": "配置项", "query": "MEM0_GRAPH_ENABLED 打开后做什么", "target": "cfg_graph"},
    {"key": "q_cfg_dream", "category": "配置项", "query": "DREAM_ENABLED 这个开关的作用", "target": "cfg_dream"},
    {"key": "q_cfg_telemetry", "category": "配置项", "query": "怎么关掉匿名遥测 MEM0_TELEMETRY", "target": "cfg_telemetry"},
    {"key": "q_cfg_structured", "category": "配置项", "query": "LLM_STRUCTURED_OUTPUT_MODE 默认值是什么", "target": "cfg_structured"},
    {"key": "q_cfg_timeout", "category": "配置项", "query": "MEM0_GRAPH_REQUEST_TIMEOUT_SECONDS 默认多少秒", "target": "cfg_timeout"},
    {"key": "q_cls_backfill", "category": "类名", "query": "QdrantBackfill 只写哪个命名向量", "target": "cls_backfill"},
    {"key": "q_cls_searchrequest", "category": "类名", "query": "SearchRequest 里 top_k 可以省略吗", "target": "cls_searchrequest"},
    {"key": "q_cls_graphclient", "category": "类名", "query": "GraphBridgeClient 的连接池怎么复用", "target": "cls_graphclient"},
    {"key": "q_cls_dreamscheduler", "category": "类名", "query": "DreamScheduler 什么时候真正执行", "target": "cls_dreamscheduler"},
    {"key": "q_cls_memoryconfig", "category": "类名", "query": "MemoryConfig 聚合了哪几个配置段", "target": "cls_memoryconfig"},
    {"key": "q_id_commit", "category": "长编号", "query": "提交 376a7d94760a1d3d2267480b813ffda34c481fea 是什么", "target": "id_commit"},
    {"key": "q_id_task", "category": "长编号", "query": "任务卡 t_4ec095eb 的要求", "target": "id_task"},
    {"key": "q_id_branch", "category": "长编号", "query": "分支 mem0/t_4ec095eb-bm25 基于什么", "target": "id_branch"},
    {"key": "q_id_image", "category": "长编号", "query": "镜像摘要 6f1c2a9b4d8e7f30a5c6b1d2e3f405162738495a6b7c8d9e0f1a2b3c4d5e6f70 对应什么", "target": "id_image"},
    {"key": "q_id_mount", "category": "长编号", "query": ".worktrees 下的子目录按什么命名", "target": "id_mount"},
    {"key": "q_zh_deploy", "category": "中文", "query": "容器重启后数据卷要怎么处理", "target": "zh_deploy"},
    {"key": "q_zh_cost", "category": "中文", "query": "预下单接口返回的 amt_pre_pay_id 有什么用", "target": "zh_cost"},
    {"key": "q_zh_meeting", "category": "中文", "query": "评审会确定的发布窗口和值守人", "target": "zh_meeting"},
    {"key": "q_zh_decay_note", "category": "中文", "query": "衰减会不会删除记忆记录", "target": "zh_decay_note"},
    {"key": "q_zh_parser", "category": "中文", "query": "解析器遇到未知字段怎么办", "target": "zh_parser"},
    {"key": "q_sem_rank", "category": "语义问法", "query": "怎么让关键词命中的记忆排得更靠前", "target": "sem_hybrid"},
    {"key": "q_sem_backfill", "category": "语义问法", "query": "为什么要给老数据补向量", "target": "sem_why_backfill"},
    {"key": "q_sem_restart", "category": "语义问法", "query": "服务重来一遍以后读不到老数据怎么办", "target": "zh_deploy"},
    {"key": "q_sem_forget", "category": "语义问法", "query": "很久没人用的记忆会不会自己消失", "target": "zh_decay_note"},
    {"key": "q_sem_duty", "category": "语义问法", "query": "上线期间谁负责盯着", "target": "zh_meeting"},
    {"key": "q_sem_schedule", "category": "语义问法", "query": "定时聚簇任务到点才跑起来", "target": "cls_dreamscheduler"},
    {"key": "q_sem_cursor", "category": "语义问法", "query": "数据量大的时候怎么一页一页往外取", "target": "filler_6"},
    {"key": "q_sem_coldstart", "category": "语义问法", "query": "服务刚起来第一个请求为什么慢", "target": "filler_1"},
    # —— 中文局部命中：查询只给中文短语，整段中文不再是一个 token ——
    {"key": "q_zh_mount_data", "category": "中文局部", "query": "重新挂载数据卷", "target": "zm_data"},
    {"key": "q_zh_mount_backup", "category": "中文局部", "query": "重新挂载备份卷", "target": "zm_backup"},
    {"key": "q_zh_code_qingluan", "category": "中文局部", "query": "内部代号青鸾的发布窗口", "target": "code_qingluan"},
    {"key": "q_zh_code_zhulong", "category": "中文局部", "query": "内部代号烛龙的批次", "target": "code_zhulong"},
    {"key": "q_zh_gray_wait", "category": "中文局部", "query": "监控窗口要满多少分钟", "target": "gray_long"},
    {"key": "q_zh_gray_observe", "category": "中文局部", "query": "保留观察期多久", "target": "gray_long"},
    {"key": "q_zh_rollback_case", "category": "中文局部", "query": "出现什么情况要立即回滚", "target": "rollback_long"},
    {"key": "q_zh_rollback_log", "category": "中文局部", "query": "回滚之后还要做什么登记", "target": "rollback_long"},
    {"key": "q_zh_escalate_repeat", "category": "中文局部", "query": "同一告警短时间内反复出现怎么办", "target": "escalate_long"},
    # —— 混合词：标识符 + 中文术语，区分点在中文短语 ——
    {"key": "q_mix_sigmoid", "category": "混合词", "query": "bm25 稀疏向量融合前按什么折算", "target": "mix_sigmoid"},
    {"key": "q_mix_idf", "category": "混合词", "query": "bm25 稀疏向量按什么加权", "target": "mix_idf"},
    {"key": "q_mix_slot", "category": "混合词", "query": "bm25 稀疏向量和稠密向量怎么分槽", "target": "mix_slot"},
    # —— 近似干扰：目标与干扰项同模板换词，查询必须靠精确中文词落到目标 ——
    {"key": "q_near_mount_cert", "category": "近似干扰", "query": "巡检记录 重新挂载证书卷", "target": "zm_cert"},
    {"key": "q_near_mount_log", "category": "近似干扰", "query": "巡检记录 重新挂载日志卷", "target": "zm_log"},
    {"key": "q_near_code_chixiao", "category": "近似干扰", "query": "内部代号赤霄的批次回填时间", "target": "code_chixiao"},
    {"key": "q_near_gray_rollback", "category": "近似干扰", "query": "灰度发布前准备回滚脚本", "target": "gray_d4"},
]


def payload_for(doc):
    """按写入路径的形态构造 payload（`text_lemmatized` 走 `lemmatize_for_bm25`）。"""
    payload = {
        "data": doc["data"],
        "text_lemmatized": lemmatize_for_bm25(doc["data"]),
        "hash": hashlib.md5(doc["data"].encode("utf-8")).hexdigest(),
        "created_at": doc["created_at"],
        "updated_at": doc["created_at"],
        "user_id": doc.get("user_id", TENANT_A),
        "attributed_to": "user",
        "access_count": 0,
        "last_accessed": None,
    }
    for field in ("valid_at", "invalid_at"):
        if doc.get(field):
            payload[field] = doc[field]
    return payload


def doc_by_key(key):
    for doc in CORPUS:
        if doc["key"] == key:
            return doc
    raise KeyError(key)
