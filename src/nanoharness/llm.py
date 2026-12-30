"""Zero-dependency OpenAI-compatible LLM client and deterministic mock provider."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol

from nanoharness._http import LLMRequestError, _KeepAlivePool


@dataclass(frozen=True)
class ToolCall:
    """Normalized function/tool call emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class TokenUsage:
    """Token accounting with KV-cache hit awareness."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0

    def add(self, other: "TokenUsage") -> None:
        """Accumulate token usage from another call in place."""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.prompt_cache_hit_tokens += other.prompt_cache_hit_tokens
        self.prompt_cache_miss_tokens += other.prompt_cache_miss_tokens

    def to_dict(self) -> dict[str, int]:
        """Serialize token usage to a plain dictionary."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
            "prompt_cache_miss_tokens": self.prompt_cache_miss_tokens,
        }


@dataclass
class LLMResponse:
    """Normalized response returned by any `LLMProvider`."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    finish_reason: str = "stop"
    latency_ms: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMProvider(Protocol):
    """Protocol implemented by LLM clients passed into `NanoAgent`."""

    default_model: str

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request and return a normalized `LLMResponse`."""
        ...


class OpenAICompatibleClient:
    """Pure-stdlib HTTP client for any OpenAI-compatible `/chat/completions` endpoint.

    Compatible with DeepSeek, OpenAI, Qwen/DashScope, vLLM, Ollama, LiteLLM, and OpenRouter.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        default_model: str = "deepseek-chat",
        timeout: float = 60.0,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
        pool_size: int = 8,
    ) -> None:
        """Initialize the OpenAI-compatible HTTP client."""
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.extra_headers = dict(extra_headers or {})
        self._pool = _KeepAlivePool(pool_size)
        self._finalizer = weakref.finalize(self, self._pool.close)

    def close(self) -> None:
        """Release idle sockets and prevent any further requests."""
        self._finalizer()

    def __enter__(self) -> OpenAICompatibleClient:
        """Open a managed client scope."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the HTTP pool at scope exit."""
        self.close()

    @staticmethod
    def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
        """Parse OpenAI-format `tool_calls` into normalized `ToolCall` objects."""
        parsed: list[ToolCall] = []
        if not isinstance(raw_calls, list):
            return parsed
        for idx, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            raw_args = str(fn.get("arguments") or "{}")
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(args_obj, dict):
                    args_obj = {"value": args_obj}
            except json.JSONDecodeError:
                args_obj = {"_raw_arguments": raw_args}
            parsed.append(
                ToolCall(
                    id=str(item.get("id") or f"call_{idx}"),
                    name=name,
                    arguments=args_obj,
                    raw_arguments=raw_args,
                )
            )
        return parsed

    @staticmethod
    def _parse_usage(raw_usage: Any) -> TokenUsage:
        """Extract standard and KV-cache token counters across OpenAI & DeepSeek formats."""
        if not isinstance(raw_usage, dict):
            return TokenUsage()
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        # DeepSeek exposes top-level prompt_cache_hit_tokens; OpenAI nests under prompt_tokens_details.cached_tokens
        cache_hit = raw_usage.get("prompt_cache_hit_tokens")
        if cache_hit is None:
            details = raw_usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cache_hit = details.get("cached_tokens", 0)
        hit_int = int(cache_hit or 0)
        miss_raw = raw_usage.get("prompt_cache_miss_tokens")
        miss_int = int(miss_raw) if miss_raw is not None else max(0, prompt_tokens - hit_int)
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_cache_hit_tokens=hit_int,
            prompt_cache_miss_tokens=miss_int,
        )

    def _build_chat_payload(
        self, messages: list[dict[str, Any]], model: str | None, temperature: float,
        *, tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None, stream: bool = False,
    ) -> dict[str, Any]:
        """Build both request variants while omitting unsupported sampling parameters."""
        target = model or self.default_model
        payload: dict[str, Any] = {"model": target, "messages": messages}
        if not target.lower().startswith(("o1", "o3", "o4-")):
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format
        if stream:
            payload["stream"] = True
        return payload

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request with automatic retry on transient failures."""
        if not self.api_key:
            raise LLMRequestError("Missing API key for OpenAICompatibleClient.")

        payload = self._build_chat_payload(
            messages, model, temperature, tools=tools, response_format=response_format,
        )
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with self._pool.request(req, self.timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                latency_ms = int((time.monotonic() - t0) * 1000)
                choices = raw.get("choices") or []
                first = choices[0] if choices else {}
                msg = (first.get("message") or {}) if isinstance(first, dict) else {}
                return LLMResponse(
                    content=str(msg.get("content") or ""),
                    reasoning_content=str(msg.get("reasoning_content") or ""),
                    tool_calls=self._parse_tool_calls(msg.get("tool_calls")),
                    usage=self._parse_usage(raw.get("usage")),
                    model=str(raw.get("model") or payload["model"]),
                    finish_reason=str(first.get("finish_reason") or "stop"),
                    latency_ms=latency_ms,
                    raw=raw,
                )
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                finally:
                    exc.close()
                last_err = LLMRequestError(f"HTTP {exc.code} from {url}: {body}")
                if exc.code in (400, 401, 403, 404):
                    raise last_err from exc
            except LLMRequestError:
                raise
            except Exception as exc:
                last_err = LLMRequestError(f"LLM request error: {exc}")

            if attempt < self.max_retries:
                time.sleep(0.5 * (2**attempt))

        raise last_err or LLMRequestError("Unknown LLM failure")

    def chat_stream(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream assistant text delta tokens from an OpenAI-compatible SSE endpoint."""
        if not self.api_key:
            raise LLMRequestError("Missing API key for OpenAICompatibleClient.")
        payload = self._build_chat_payload(messages, model, temperature, stream=True)
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with self._pool.request(req, self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line.removeprefix("data:").strip()
                    if chunk == "[DONE]":
                        if isinstance(resp, http.client.HTTPResponse) and not resp.will_close:
                            # Drain the final delimiter and chunk terminator, never an unbounded stream.
                            if resp.chunked or (resp.length is not None and resp.length <= 4096):
                                resp.read(4096)
                        break
                    try:
                        obj = json.loads(chunk)
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            yield str(text)
                    except json.JSONDecodeError:
                        continue
        except urllib.error.HTTPError as exc:
            exc.close()
            raise LLMRequestError(f"LLM stream error: {exc}") from exc
        except Exception as exc:
            raise LLMRequestError(f"LLM stream error: {exc}") from exc


class ScriptedMockLLM:
    """Deterministic in-memory LLM provider for offline demos, benchmarks, and unit tests."""

    def __init__(
        self,
        responses: list[LLMResponse] | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, str], LLMResponse],
        *,
        default_model: str = "mock-fast",
    ) -> None:
        """Initialize with either a fixed list of responses or a dynamic handler function."""
        self.default_model = default_model
        self._responses = list(responses) if isinstance(responses, list) else None
        self._handler = responses if callable(responses) else None
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Record the call and return the next scripted or dynamically computed response."""
        used_model = model or self.default_model
        self.calls.append(
            {
                "model": used_model,
                "messages": list(messages),
                "tools": tools,
                "temperature": temperature,
                "response_format": response_format,
            }
        )
        if self._handler is not None:
            return self._handler(messages, tools, used_model)
        assert self._responses is not None
        if not self._responses:
            return LLMResponse(content="(no more scripted responses)", model=used_model)
        return self._responses.pop(0)
