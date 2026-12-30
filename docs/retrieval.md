# 接入其他检索数据库

默认只使用 SQLite。可选的外部数据库负责召回候选 ID，SQLite 保留会话、原始记忆和审批记录。框架只从本地有效记录中读取正文，按层过滤，合并 FTS5 的最多 50 个候选，用原有的关键词、向量、时间衰减和置信度重排。数据库返回的排序用于确定候选范围，不直接替代本地打分。

## 选择模式

| 使用场景 | 配置 | 行为 |
|---|---|---|
| 短关键词、精确匹配 | 默认 `SQLiteMemoryStore()` | SQLite 倒排索引与 FTS5 |
| 大量带向量的记忆 | `retrieval_backend=index, embedding_fn=embed` | 默认 `vector` 模式，仅有效查询向量触发外部召回 |
| 关键词和向量都由外部库预筛 | `retrieval_mode="all"` | 非空普通查询也可走外部后端 |
| 检查结果差异 | 同一 SQLite 文件另开一个不带后端的 Store，传相同的向量函数并将 max_vector_scan 提高至覆盖活跃记录 | 本地精确检索对照 |

安装可选依赖并运行[离线示例](../examples/duckdb_retrieval.py)。

```sh
python3 -m pip install '.[duckdb]'
python3 examples/duckdb_retrieval.py
python3 benchmarks/vector_search.py
```

```python
from nanoharness import DuckDBRetrieval, SQLiteMemoryStore

def embed(text):
    # 演示用二维向量，生产环境使用同一个版本的嵌入模型。
    return [1., 0.] if any(w in text for w in ("车票", "铁路")) else [0., 1.]

with DuckDBRetrieval("index.duckdb") as index:
    with SQLiteMemoryStore("source.db", embedding_fn=embed,
                           retrieval_backend=index, candidate_limit=128,
                           retrieval_fallback=False) as memory:
        memory.upsert_memory(mem_key="出行", mem_value="预订早班车票")
        memory.sync_retrieval()
        print(memory.search_memories("铁路", limit=5))
```

- 本地向量查询默认在 2,000 条活跃记录以内精确计算，超过后只重排近期窗口和 FTS5 命中。使用外部索引时优先采用外部候选。新写入的向量用 float32 BLOB 保存，原 JSON 列保留兼容读取。旧库首次启用外部检索时会生成随机命名空间和增量变更表。按 ID 仅保留最后一次变更。每次外部检索前自动追平，每批最多 512 条。也可在批量写入后主动调用 `sync_retrieval()`。SQLite 提交后外部库才同步，回调期间不占用 SQLite 连接锁。
- 已有记录缺失向量时不会自动补算。更换嵌入模型需在独立数据副本中按新模型重建向量和索引。勿将同一数据库的克隆作为独立用户库共用索引，两份副本会继承同一命名空间。恢复旧备份时请使用新索引文件。
- `candidate_limit` 默认 250，可取 1 到 800。值越小，参与本地重排的行越少，可能遗漏因时间、置信度或混合排名而靠前的结果。查询涉及同义词扩展、空查询或请求数量超过候选上限时使用本地路径。DuckDB 适配器做向量化扫描，数据量很大时可实现近似最近邻适配器。
- 默认 `retrieval_fallback=True`。异常、无效 ID 或检测到并发变更时回到本地路径，可能提高尾延迟。设为 `False` 可让异常直接抛出，适合压测和要求确定路径的场景。空候选属于正常结果。外部服务必须自行设置连接、读取、语句超时。关闭 Store 不会关闭调用方传入的后端。
- 外部索引持有词元和向量，可包含敏感信息。仅连接可信数据库，为其配置访问控制、保留期限和删除流程。源库删除或停用后仍要处理外部索引副本。

## 自定义适配器

实现 [RetrievalBackend](../src/nanoharness/retrieval.py) 三个方法即可传入 `retrieval_backend`。内置实现为 DuckDB。PostgreSQL/pgvector、Qdrant 或其他服务需要自己的适配器和驱动。

1. `revision(namespace) -> int` 返回已提交版本，新命名空间返回 0。
2. `apply(namespace, previous, revision, changes)` 在事务内检查当前版本等于 previous，按 `(namespace, memory_id)` 写入或替换。每个 `IndexChange` 含层、去重词元和向量，空层表示移除记录。数据与新版本应原子提交。并发冲突或部分写失败时抛出异常。没有多行事务的系统可用独立版本快照与原子指针切换。
3. `search(query) -> Sequence[int]` 先校验版本和命名空间，按层过滤，再做候选排序。空 layers 表示不限层。返回至多 `query.limit` 个正整数 ID。不要返回正文或跨命名空间搜索。适配器必须支持并发访问或自行串行化。

例如 pgvector 实现可以给文档表设置 `(namespace, mid)` 联合主键，词元用数组索引，向量使用固定维度列和余弦距离。按命名空间与层限制查询，合并两路候选后再截断。上线前用实际文档测量 Top-K 重合率、延迟、索引体积和同步耗时。仓库的[适配器测试](../tests/test_backends.py)覆盖增量更新、重开、隔离、异常回退和并发变更。
