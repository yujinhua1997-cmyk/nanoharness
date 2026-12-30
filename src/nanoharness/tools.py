"""Declarative `@tool` registry with nested JSON Schema inference and runtime argument validation/coercion."""

from __future__ import annotations

import dataclasses
import inspect
import threading
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

from nanoharness.harness.permissions import PermissionDecision, PermissionGateway, ToolRiskTier


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and callable backing a registered agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    tier: ToolRiskTier = ToolRiskTier.L0_READ_ONLY
    tags: list[str] = field(default_factory=list)

    def to_openai_schema(self) -> dict[str, Any]:
        """Export tool metadata as an OpenAI Function Calling definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_mcp_schema(self) -> dict[str, Any]:
        """Export tool metadata as a Model Context Protocol (MCP) tool descriptor."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters,
        }


def _is_typed_dict(annotation: Any) -> bool:
    """Return True if `annotation` is a `typing.TypedDict` class."""
    return isinstance(annotation, type) and issubclass(annotation, dict) and hasattr(annotation, "__annotations__")


def _python_type_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation (including nested dataclass/TypedDict) into JSON Schema."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    if origin is typing.Union or origin is types.UnionType:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])
        return {"type": "string"}

    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if origin in (list, tuple, set):
        item_schema = _python_type_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        try:
            hints = get_type_hints(annotation)
        except Exception:
            hints = {}
        props: dict[str, Any] = {}
        req: list[str] = []
        for f in dataclasses.fields(annotation):
            props[f.name] = _python_type_to_json_schema(hints.get(f.name, f.type))
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                req.append(f.name)
        return {"type": "object", "properties": props, "required": req}
    if _is_typed_dict(annotation):
        try:
            hints = get_type_hints(annotation)
        except Exception:
            hints = getattr(annotation, "__annotations__", {})
        props = {k: _python_type_to_json_schema(v) for k, v in hints.items()}
        req = list(getattr(annotation, "__required_keys__", props.keys()))
        return {"type": "object", "properties": props, "required": sorted(req)}
    return {"type": "string"}


def infer_parameters_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """Infer an OpenAI-compatible JSON Schema object from a Python callable signature."""
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        ann = hints.get(pname, param.annotation)
        prop = _python_type_to_json_schema(ann)
        if param.default is not inspect.Parameter.empty:
            prop["default"] = param.default
        else:
            required.append(pname)
        properties[pname] = prop

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def _coerce_value(val: Any, schema: dict[str, Any], field_name: str) -> tuple[Any, str | None]:
    """Validate and safely coerce a single tool argument against its JSON Schema type."""
    expected = schema.get("type")
    if val is None or not expected:
        return val, None

    if expected == "integer":
        if isinstance(val, bool):
            return val, f"Parameter '{field_name}' expects integer, got boolean."
        if isinstance(val, int):
            return val, None
        if isinstance(val, float) and val.is_integer():
            return int(val), None
        if isinstance(val, str):
            s = val.strip()
            if s.lstrip("-").isdigit():
                return int(s), None
        return val, f"Parameter '{field_name}' expects integer, got {type(val).__name__} ({val!r})."

    if expected == "number":
        if isinstance(val, bool):
            return val, f"Parameter '{field_name}' expects number, got boolean."
        if isinstance(val, (int, float)):
            return float(val), None
        if isinstance(val, str):
            try:
                return float(val.strip()), None
            except ValueError:
                pass
        return val, f"Parameter '{field_name}' expects number, got {type(val).__name__} ({val!r})."

    if expected == "boolean":
        if isinstance(val, bool):
            return val, None
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes"):
                return True, None
            if low in ("false", "0", "no"):
                return False, None
        return val, f"Parameter '{field_name}' expects boolean, got {type(val).__name__} ({val!r})."

    if expected == "string":
        if isinstance(val, str):
            return val, None
        if isinstance(val, (int, float, bool)):
            return str(val), None
        return val, f"Parameter '{field_name}' expects string, got {type(val).__name__}."

    if expected == "array":
        if not isinstance(val, list):
            return val, f"Parameter '{field_name}' expects array, got {type(val).__name__}."
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            coerced_items: list[Any] = []
            for idx, item in enumerate(val):
                c_item, err = _coerce_value(item, item_schema, f"{field_name}[{idx}]")
                if err:
                    return val, err
                coerced_items.append(c_item)
            return coerced_items, None
        return val, None

    if expected == "object":
        if not isinstance(val, dict):
            return val, f"Parameter '{field_name}' expects object, got {type(val).__name__}."
        props = schema.get("properties")
        req = schema.get("required") or []
        if isinstance(props, dict):
            out = dict(val)
            for rk in req:
                if rk not in out:
                    return val, f"Missing required field '{field_name}.{rk}'."
            for k, sub_schema in props.items():
                if k in out and isinstance(sub_schema, dict):
                    c_sub, err = _coerce_value(out[k], sub_schema, f"{field_name}.{k}")
                    if err:
                        return val, err
                    out[k] = c_sub
            return out, None
        return val, None

    return val, None


def validate_and_coerce_args(defn: ToolDefinition, raw_args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate required fields and coerce LLM arguments against `defn.parameters`."""
    schema = defn.parameters or {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []

    coerced = dict(raw_args or {})
    errors: list[str] = []

    for req_key in required:
        if req_key not in coerced or coerced[req_key] is None:
            errors.append(f"Missing required parameter '{req_key}'.")

    for key, prop_schema in props.items():
        if key in coerced and isinstance(prop_schema, dict):
            new_val, err = _coerce_value(coerced[key], prop_schema, key)
            if err:
                errors.append(err)
            else:
                coerced[key] = new_val

    return coerced, errors


class ToolRegistry:
    """Declarative registry that binds Python callables to JSON Schema, risk tiers, and MCP."""

    def __init__(self, *, strict_validation: bool = True) -> None:
        """Initialize an empty tool registry with optional strict argument validation."""
        self._lock = threading.RLock()
        self._tools: dict[str, ToolDefinition] = {}
        self.strict_validation = bool(strict_validation)

    def register(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        tier: ToolRiskTier = ToolRiskTier.L0_READ_ONLY,
        parameters: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> ToolDefinition:
        """Register a Python callable as an agent tool."""
        tool_name = (name or func.__name__).strip()
        desc = (description or inspect.getdoc(func) or f"Execute {tool_name}").strip()
        schema = parameters or infer_parameters_schema(func)
        defn = ToolDefinition(
            name=tool_name,
            description=desc,
            parameters=schema,
            func=func,
            tier=tier,
            tags=list(tags or []),
        )
        with self._lock:
            if tool_name in self._tools:
                raise ValueError(f"Tool already registered: {tool_name}")
            self._tools[tool_name] = defn
        return defn

    def tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        tier: ToolRiskTier = ToolRiskTier.L0_READ_ONLY,
        parameters: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator for declaratively registering a tool with its risk tier."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            """Register the decorated function and return it unchanged."""
            self.register(
                fn,
                name=name,
                description=description,
                tier=tier,
                parameters=parameters,
                tags=tags,
            )
            return fn

        return _decorator

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a registered tool by name."""
        with self._lock:
            return self._tools.get(name)

    def authorize(self, name: str, gateway: PermissionGateway) -> PermissionDecision:
        """Use the live, append-only registry as the minimum risk level."""
        definition = self.get(name)
        if definition is None:
            return PermissionDecision(False, gateway.default_unknown_tier, reason=f"Unknown tool: {name}")
        return gateway.check(name, registered_tier=definition.tier)

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tool definitions in insertion order."""
        with self._lock:
            return list(self._tools.values())

    def tier_map(self) -> dict[str, ToolRiskTier]:
        """Return `{tool_name: ToolRiskTier}` for configuring `PermissionGateway`."""
        return {t.name: t.tier for t in self.list_tools()}

    def to_openai_tools(self, *, max_tier: ToolRiskTier | None = None) -> list[dict[str, Any]]:
        """Export registered tools as OpenAI Function Calling tool schemas."""
        result: list[dict[str, Any]] = []
        for t in self.list_tools():
            if max_tier is not None and t.tier > max_tier:
                continue
            result.append(t.to_openai_schema())
        return result

    def to_mcp_tools(self) -> list[dict[str, Any]]:
        """Export registered tools in standard MCP `tools/list` schema."""
        return [t.to_mcp_schema() for t in self.list_tools()]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Validate, coerce, and invoke a registered tool with filtered keyword arguments."""
        defn = self.get(name)
        if defn is None:
            return {"error": f"Unknown tool: {name}"}

        args = dict(arguments or {})
        if self.strict_validation:
            args, val_errors = validate_and_coerce_args(defn, args)
            if val_errors:
                return {
                    "error": f"Invalid arguments for tool '{name}': " + "; ".join(val_errors),
                    "validation_errors": val_errors,
                }

        sig = inspect.signature(defn.func)
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_kwargs:
            call_args = args
        else:
            allowed = set(sig.parameters.keys())
            call_args = {k: v for k, v in args.items() if k in allowed}
        try:
            return defn.func(**call_args)
        except Exception as exc:
            return {"error": f"Tool '{name}' execution failed: {exc}"}
