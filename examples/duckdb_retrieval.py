"""Offline example. Install the optional duckdb extra before running."""
from pathlib import Path
from tempfile import TemporaryDirectory

from nanoharness import DuckDBRetrieval, LLMResponse, ScriptedMockLLM, UserWorkspace


def embed(text: str) -> list[float]:
    """Small illustrative vocabulary. Substitute a real embedding provider in production."""
    if any(word in text.lower() for word in ("travel", "train", "rail")):
        return [1.0, 0.0]
    return [0.0, 1.0]


def main() -> None:
    with TemporaryDirectory() as root, DuckDBRetrieval(Path(root) / "index.duckdb") as index:
        for name, preference in (("alice", "morning train"), ("bob", "evening train")):
            llm = ScriptedMockLLM([LLMResponse(content="Request received.")])
            with UserWorkspace(root, name, llm=llm, embedding_fn=embed,
                               retrieval_backend=index, retrieval_fallback=False) as user:
                user.memory.upsert_memory(mem_key="transport", mem_value=preference)
                user.memory.sync_retrieval()  # Optional warm-up. Search also synchronizes.
                user.agent.run("Travel by rail", session_id="same-session-id")
                assert preference in llm.calls[0]["messages"][-1]["content"]
                print(name, user.memory.search_memories("rail")[0]["mem_value"])


if __name__ == "__main__":
    main()
