# 批量写入与持久化适配器

## 会话与运行记录

```python
from nanoharness import FlightRecorder, SQLiteMemoryStore

with SQLiteMemoryStore("memory.db") as memory:
    ids = memory.add_messages("s1", [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi", "metadata": {"run_id": "r1"}},
    ], create_session=True)

with FlightRecorder("runs.db") as recorder:
    recorder.save_runs([{"run_id": "r1", "session_id": "s1", "tape": {"final_reply": "Hi"}}])
```

每个方法在返回前完成一次事务。失败回滚本次调用，两个库之间没有分布式事务。空批不会创建会话。消息 ID 按输入顺序返回。重复的 run_id 最后一条覆盖前面的记录。调用方应将大型迭代器切成有限批次，例如每批 64 条，避免一次性驻留内存。单条写入继续使用 add_message 和 save_run。

默认 SQLiteMemoryStore 下，Agent 自动分配的新会话和首条用户消息一起提交。指定 session_id、历史会话和自定义记忆子类沿用原路径。模型和工具执行期间不持有数据库写锁。助手消息、运行记录、工作流执行权及结果仍分别提交。

## 选择运行记录数据库

安装可选依赖 `python3 -m pip install '.[duckdb]'` 后可使用 DuckDB。以下配置只改变运行记录，记忆检索和工作流检查点独立配置。

```python
from nanoharness import DuckDBRunBackend, FlightRecorder

with DuckDBRunBackend("runs.duckdb") as backend, FlightRecorder(backend=backend) as recorder:
    recorder.save_runs([{"run_id": "r2"}, {"run_id": "r3"}])
    print(recorder.get_run("r2"))
```

直接注入的后端由调用方关闭。默认 FlightRecorder 自行关闭 SQLite 连接。DuckDB 适配器使用进程内互斥锁，适用于单写入进程。切换后端不会迁移既有记录。需要隔离用户时可用以下工厂，工作区将按顺序关闭 Agent、记录器和后端。

```python
from nanoharness import DuckDBRunBackend, UserWorkspace

def open_workspace(root, authenticated_id, llm):
    return UserWorkspace(
        root, authenticated_id, llm=llm,
        run_backend_factory=lambda directory: DuckDBRunBackend(directory / "runs.duckdb"),
    )
```

工厂收到当前用户的专属目录。自定义远程后端需在所有读写及主键约束中使用对应租户命名空间，禁止跨用户复用未分区的数据表。

## 接入其他数据库

实现 [RunBackend](../src/nanoharness/persistence.py) 的三个方法。write 接收按顺序排列的 RunRow，整批原子写入并按 run_id 覆盖。get 对缺失 ID 返回 None。recent 按创建时间降序返回，负数表示不限条数。适配器应支持并发访问，失败向调用方抛出异常。可参考 tests/test_persistence.py 的 check_store 复用读写、并发与重开测试。

FlightRecorder 在调用 write 前对 tape 做密钥脱敏并移除待审批签名。不要把敏感信息放入其他字段。可选 JSONL 镜像在数据库提交后追加，无法与数据库一起回滚。

工作流可独立实现 [CheckpointStore](../src/nanoharness/workflow.py)，通过 DurableWorkflow(checkpoint_store=store) 注入。save 保存独立快照，load 恢复快照及副作用。claim_step 必须在执行外部调用前原子持久化执行权，已完成返回缓存，未决抛出 StepUnresolvedError。save_side_effect 应在同一事务内保留首次结果并解除声明。仅实现普通查询后插入无法保证并发互斥。

## 轨迹录制与后台上报

```python
from nanoharness import FlightRecorder

with FlightRecorder("runs.db") as recorder:
    recorder.save_run({"run_id": "demo", "tape": {"final_reply": "ok"}}, return_clean=False)
    result = recorder.push_otel_otlp("demo", endpoint="http://127.0.0.1:4318/v1/traces",
                                    timeout=2.0, background=True)
    if result.get("dropped"):
        print(result["error"])
```

默认 save_run 返回脱敏字典。传入 return_clean=False 时仍同步写库并返回 None。JSONL 镜像以记录器实例为单位串行追加，多个进程或多个记录器写同一镜像文件时需要额外协调。

默认同步上报返回收集器状态。直连时每个记录器按需创建容量为 4 的连接池，按源站复用，代理与 NO_PROXY 规则和模型客户端一致。后台模式仍由调用线程读取轨迹并构造请求，网络发送由单个后台线程负责。queued 表示已入队，spans_sent 在这个模式下表示提交的跨度数。最多另有 64 个请求等待，满时拒绝新请求并返回 dropped。发送失败不会持久化重试。需要确认接收状态时请使用同步模式。

使用 with 或显式 close()。关闭时最多等待一秒处理已入队请求，随后丢弃尚未出队的请求。正在进行的网络操作可能继续到响应或超时，返回时释放连接。子进程应新建记录器。
