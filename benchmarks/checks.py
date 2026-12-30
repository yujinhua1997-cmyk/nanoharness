"""Local correctness observations using synthetic data only. No network or external effects."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from nanoharness import (LLMResponse, NanoAgent, ScriptedMockLLM, SQLiteCheckpointStore,
                         SQLiteMemoryStore, StepUnresolvedError, ToolCall, ToolRegistry, ToolRiskTier, WorkflowContext)
from nanoharness.workflow import WorkflowRunState


def model(name, n=1):
    return ScriptedMockLLM([LLMResponse(tool_calls=[
        ToolCall(id=str(i), name=name, arguments={"index": i} if n > 1 else {}) for i in range(n)]),
        LLMResponse(content="ok")])


def observations():
    result = {}
    with SQLiteCheckpointStore() as store:
        barrier = threading.Barrier(2)
        calls = []
        def effect():
            calls.append(True)
            time.sleep(.02)
            return True

        def run_step(_):
            ctx = WorkflowContext(run=WorkflowRunState("same", "running"),
                                  store=store, node_name="node")
            barrier.wait(timeout=3)
            try:
                return ctx.step_once("key", effect)
            except StepUnresolvedError:
                return False
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run_step, range(2)))
        result["same_key_effect_count"] = len(calls)

    with SQLiteMemoryStore() as memory:
        memory.create_session(session_id="long")
        for i in range(201):
            memory.add_message("long", "user" if i % 2 == 0 else "assistant", f"m{i}")
        agent = NanoAgent(llm=ScriptedMockLLM([]), tools=ToolRegistry(), memory=memory)
        _, history = agent._compact_if_needed("long")
        result["last_of_201_expected_m200"] = history[-1]["content"]
        memory.upsert_memory(mem_key="marker", mem_value="synthetic")

        class Capture:
            default_model = "offline"

            def chat(self, messages, **kwargs):
                result["shared_store_recall_in_fresh_session"] = "synthetic" in messages[-1]["content"]
                return LLMResponse(content="ok")

        NanoAgent(llm=Capture(), tools=ToolRegistry(), memory=memory).run("marker", session_id="fresh")

    @dataclass
    class Answer:
        value: str

    marker = "sk-" + "x" * 20
    llm = ScriptedMockLLM([LLMResponse(content=json.dumps({"value": marker}))])
    res = NanoAgent(llm=llm, tools=ToolRegistry(), max_verifier_retries=0).run(
        "test", response_model=Answer)
    result["synthetic_marker"] = dict(status=res.status, reply=marker in res.reply,
                                      parsed=marker in str(res.parsed))

    tools = ToolRegistry()
    agent = NanoAgent(llm=model("noop"), tools=tools)
    invocations = []
    tools.register(lambda: invocations.append(True), name="noop", tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
    result["late_l3_pending_count"] = len(agent.run("test").pending_actions)

    tools = ToolRegistry()
    result["late_l3_called"] = bool(invocations)
    release = threading.Event()
    done = []
    @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
    def slow(index: int):
        release.wait(timeout=2)
        done.append(True)
        return "ok"
    agent = NanoAgent(llm=model("slow", 4), tools=tools, tool_timeout_seconds=.02)
    start = time.perf_counter()
    res = agent.run("test")
    elapsed = time.perf_counter() - start
    before = len(done)
    release.set()
    deadline = time.monotonic() + 2
    while len(done) < 4 and time.monotonic() < deadline:
        time.sleep(.005)
    result["four_tools_20ms"] = dict(status=res.status, elapsed_ms=round(elapsed*1000, 2),
                                    finished_after_return=len(done)-before)
    return result


if __name__ == "__main__":
    print(json.dumps(observations(), indent=2))
