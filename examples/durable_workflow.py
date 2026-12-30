"""Minimalist DurableWorkflow example: SQLite checkpoints, step_once idempotency, HITL pause/resume, and bounded fan-out.

Run offline with zero setup:
    PYTHONPATH=src python3 examples/durable_workflow.py
"""

from __future__ import annotations

import json
from typing import Any

from nanoharness import DurableWorkflow, HumanReviewPause, SQLiteCheckpointStore, WorkflowContext


def run_workflow_demo() -> dict[str, Any]:
    """Run a 2-node durable workflow demonstrating at-most-once side effects across HITL pause/resume."""
    effect_counter = {"external_calls": 0}
    store = SQLiteCheckpointStore(":memory:")
    try:
        wf = DurableWorkflow(store)

        def fetch_and_score(state: dict[str, Any]) -> dict[str, Any]:
            """Process items in parallel with bounded wave concurrency."""
            results = DurableWorkflow.map_bounded(
                state["items"],
                lambda x: {"item": x, "score": len(x) * 10},
                max_workers=3,
            )
            return {"scored": results}

        def notify_and_wait_approval(state: dict[str, Any], ctx: WorkflowContext) -> dict[str, Any]:
            """Execute an idempotent side effect ONCE, then pause for human approval."""
            ticket = ctx.step_once(
                "create_review_ticket",
                lambda: (
                    effect_counter.__setitem__("external_calls", effect_counter["external_calls"] + 1)
                    or {"ticket_id": "REV-101"}
                ),
            )
            if not state.get("approved"):
                raise HumanReviewPause({"ticket": ticket, "scored": state["scored"]}, ttl_seconds=300)
            return {"ticket": ticket, "finalized": True}

        wf.add_node("fetch_and_score", fetch_and_score).add_node("notify_and_wait_approval", notify_and_wait_approval)

        paused = wf.run({"items": ["alpha", "beta", "gamma"]}, run_id="demo_wf_01")
        resumed = wf.resume("demo_wf_01", human_input={"approved": True})
        return {
            "paused_status": paused.status,
            "resumed_status": resumed.status,
            "external_calls_executed": effect_counter["external_calls"],  # Always 1, never duplicated!
            "ticket": resumed.state.get("ticket"),
            "scored_count": len(resumed.state.get("scored") or []),
        }
    finally:
        store.close()


if __name__ == "__main__":
    print(json.dumps(run_workflow_demo(), indent=2, ensure_ascii=False))
