"""Deadline, overload and timeout behavior with synthetic tools."""
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from nanoharness import (LLMResponse, NanoAgent, ScriptedMockLLM, ToolCall,
                         ToolExecutor, ToolRegistry, ToolRiskTier, current_tool_context)


def model():
    return ScriptedMockLLM([LLMResponse(tool_calls=[ToolCall(id="c", name="write", arguments={})]),
                            LLMResponse(content="ok")])


class ToolExecutionTests(unittest.TestCase):
    def test_batch_deadline_keeps_fast_result_and_signals_running_tools(self):
        stopped = []
        def work(i):
            if i == 1:
                return "fast"
            ctx = current_tool_context()
            if ctx.cancel_event.wait(1) and ctx.cancelled():
                stopped.append(i)

        with ToolExecutor(4) as pool:
            start = time.monotonic()
            results = pool.run(work, [0, 1, 2, 3], .1)
            self.assertLess(time.monotonic() - start, .28)
            self.assertEqual(results[1], "fast")
            for i in (0, 2, 3):
                self.assertEqual(results[i].code, "execution_timeout")
        self.assertEqual(sorted(stopped), [0, 2, 3])
        self.assertIsNone(current_tool_context())

    def test_queued_timeout_never_runs_and_overload_recovers(self):
        release, started = threading.Event(), threading.Event()
        seen = []
        def block(i):
            seen.append(i)
            started.set()
            release.wait(2)
            return i

        with ToolExecutor(1, max_queue=1) as pool, ThreadPoolExecutor(1) as calls:
            future = calls.submit(pool.run, block, [1], 2)
            try:
                self.assertTrue(started.wait(1))
                queued, busy = pool.run(block, [2, 3], .05)
                self.assertEqual(queued.code, "queue_timeout")
                self.assertEqual(busy.code, "overloaded")
            finally:
                release.set()
            self.assertEqual(future.result(), [1])
            self.assertEqual(pool.run(block, [4], 1), [4])
            self.assertEqual(seen, [1, 4])

    def test_write_timeout_stops_loop_and_approval_cannot_replay(self):
        for tier in (ToolRiskTier.L1_SAFE_WRITE, ToolRiskTier.L3_CONFIRM_REQUIRED):
            registry = ToolRegistry()
            writes = []
            @registry.tool(tier=tier)
            def write():
                writes.append(True)
                current_tool_context().cancel_event.wait(1)

            with NanoAgent(llm=model(), tools=registry, tool_timeout_seconds=.05) as agent:
                result = agent.run("test")
                if tier == ToolRiskTier.L3_CONFIRM_REQUIRED:
                    proposal, = result.pending_actions
                    outcome = agent.execute_confirmed_action(proposal)
                    self.assertIsNone(outcome["executed"])
                    self.assertEqual(outcome["execution_error"], "execution_timeout")
                    self.assertFalse(agent.execute_confirmed_action(proposal)["executed"])
                else:
                    self.assertEqual(result.status, "tool_outcome_unknown")
                    self.assertEqual(len(agent.llm.calls), 1)
                    self.assertEqual(result.tool_traces[0]["execution_error"], "execution_timeout")
            self.assertEqual(writes, [True])

    def test_injected_pool_ownership_and_parallel_limit(self):
        with ToolExecutor(4) as pool:
            with NanoAgent(llm=model(), tools=ToolRegistry(), tool_executor=pool) as agent:
                pass
            with self.assertRaises(RuntimeError):
                agent.run("closed")
            def job(i):
                return i
            self.assertEqual(pool.run(job, [1, 2, 3], None, max_parallel=1), [1, 2, 3])
            with self.assertRaisesRegex(RuntimeError, "Nested"):
                pool.run(lambda i: pool.run(job, [i], None), [1], None)
