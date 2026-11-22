"""Tool: frozen dataclass binding a handler callable to a name, guards, and concurrency."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import math
import types
import typing
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from types import MappingProxyType
from typing import Any, get_args, get_origin, get_type_hints

from .exceptions import GuardError, HandlerError
from .field import MISSING, FieldInfo, bare_type, get_field_info
from .permission import PermissionGuard
from .schema import build_tool_schema
from .tool_access import AccessDescriptor
from .types import ToolName

type JSONSchema = dict[str, Any]

logger = logging.getLogger(__name__)

# Maps JSON Schema primitive type names to Python types used for validation.
SCHEMA_JSON_TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def _coerce_scalar(value: str, target: type) -> Any:
    if target is bool:
        normalized = value.strip().lower()
        return {"true": True, "false": False}.get(normalized, value)
    if target in (int, float):
        try:
            converted = target(value)
        except ValueError:
            return value
        if isinstance(converted, float) and not math.isfinite(converted):
            return value
        return converted
    return value


def _coercion_targets(hint: Any) -> set[type]:
    origin = get_origin(hint)
    if origin is typing.Annotated:
        return _coercion_targets(get_args(hint)[0])
    if origin is types.UnionType or origin is typing.Union:
        return {bare_type(argument) for argument in get_args(hint) if argument is not type(None)}
    return {bare_type(hint)}


def _contains_non_finite_number(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_contains_non_finite_number(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_non_finite_number(item) for item in value.values())
    return False


def _coerce_model_argument(value: Any, hint: Any, *, strict: bool) -> Any:
    """Repair common model-side JSON double encoding before validation.

    The advertised schema remains unchanged. Only strings that cleanly decode
    to the declared list, numeric, or boolean type are converted; every other
    value follows the existing validation error path.
    """
    if not strict and not isinstance(value, bool) and isinstance(value, str):
        targets = _coercion_targets(hint)
        if str in targets:
            return value
        if list in targets:
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError):
                pass
            else:
                if isinstance(parsed, list) and not _contains_non_finite_number(parsed):
                    return parsed
        for target in (bool, int, float):
            if target in targets:
                converted = _coerce_scalar(value, target)
                if not isinstance(converted, str):
                    return converted
    return value


def hint_from_json_schema(prop_schema: dict[str, Any]) -> Any:
    """Return the Python type hint for a single JSON Schema property definition."""
    t = prop_schema.get("type")
    if isinstance(t, list):
        # JSON Schema permits type arrays, including nullable MCP arguments.
        if not t or not all(isinstance(item, str) for item in t):
            return object
        hint: Any = SCHEMA_JSON_TYPE_MAP.get(t[0], object)
        for item in t[1:]:
            hint = hint | SCHEMA_JSON_TYPE_MAP.get(item, object)
        return hint
    if isinstance(t, str):
        return SCHEMA_JSON_TYPE_MAP.get(t, object)
    any_of = prop_schema.get("anyOf")
    if any_of is not None:
        non_null = [s for s in any_of if s.get("type") != "null"]
        has_null = len(non_null) < len(any_of)
        if len(non_null) == 1:
            inner = hint_from_json_schema(non_null[0])
            return (inner | None) if has_null else inner
    return object


# Set to the tool's ``context`` value before each handler invocation.
# Handlers that cannot receive context as a parameter retrieve it via ``CONTEXT.get()``.
CONTEXT: ContextVar[Any] = ContextVar("CONTEXT")


def _default_format_stream_result(chunks: list[tuple[float, str, str]]) -> str:
    """Default streaming-aggregator: join all text, discard keys/timestamps."""
    return "".join(text for _, _, text in chunks)


@dataclass(frozen=True, slots=True)
class Safety:
    """What a handler does to the world outside the process.

    A handler declares this once, with `read_only_tool` or `destructive_tool`. The tool that
    binds the handler carries the same flags, so a caller reads them without the handler.
    """

    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False


def read_only_tool[F: Callable[..., Any]](handler: F) -> F:
    """Declare that the handler changes nothing and can be repeated.

    A caller that approves calls on its own can run it without asking.
    """
    setattr(handler, "__axio_safety__", Safety(read_only=True, idempotent=True))
    return handler


def destructive_tool[F: Callable[..., Any]](handler: F) -> F:
    """Declare that the handler can destroy or overwrite something, or spend a resource.

    A caller that approves calls on its own is expected to stop at this one.
    """
    setattr(handler, "__axio_safety__", Safety(destructive=True))
    return handler


@dataclass(frozen=True, slots=True)
class Tool[T]:
    name: ToolName
    handler: Callable[..., Awaitable[Any]]
    description: str = ""
    guards: tuple[PermissionGuard, ...] = ()
    concurrency: int | None = None

    #: The call changes nothing outside the process and has no other effect.
    #:
    #: The three flags below are not arguments: a tool knows its own implementation, and
    #: nothing outside it does. A handler declares them with `read_only_tool` or
    #: `destructive_tool`, and a tool class states them for every tool of its kind.
    read_only: bool = field(init=False, default=False)

    #: The call can destroy or overwrite something, or spend a resource. A caller that
    #: approves calls on its own is expected to stop at this one.
    destructive: bool = field(init=False, default=False)

    #: The same call with the same arguments can be repeated safely.
    idempotent: bool = field(init=False, default=False)

    context: T = field(default=MappingProxyType({}), compare=False)  # type: ignore[assignment]
    schema: MappingProxyType[str, Any] = field(default=MappingProxyType({}), repr=False, compare=False)
    access: AccessDescriptor | None = field(default=None, kw_only=True, repr=False, compare=False)
    permission_identity: str = field(default="", kw_only=True, repr=False)
    _semaphore: asyncio.Semaphore | None = field(init=False, default=None, repr=False, compare=False)
    _fields: Mapping[str, tuple[Any, FieldInfo]] = field(
        init=False, repr=False, compare=False, default_factory=lambda: MappingProxyType({})
    )
    _accepts_var_kwargs: bool = field(init=False, default=False, repr=False, compare=False)
    _schema_explicit: bool = field(init=False, default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.access is None:
            object.__setattr__(self, "access", getattr(self.handler, "__axio_access__", None))
        declared = getattr(self.handler, "__axio_safety__", None)
        if isinstance(declared, Safety):
            # A tool class states what every tool of its kind does, so it is not overwritten.
            # Otherwise the handler says it, which is the only other place that knows.
            if not self.read_only and not self.destructive:
                object.__setattr__(self, "read_only", declared.read_only)
                object.__setattr__(self, "destructive", declared.destructive)
            elif self.read_only and declared.destructive or self.destructive and declared.read_only:
                raise ValueError(
                    f"Tool {self.name!r} is {'read-only' if self.read_only else 'destructive'}, "
                    f"and its handler declares the opposite."
                )
            if not self.idempotent:
                object.__setattr__(self, "idempotent", declared.idempotent)
        if self.read_only and self.destructive:
            raise ValueError(f"Tool {self.name!r} cannot be both read-only and destructive.")
        if not inspect.iscoroutinefunction(self.handler):
            raise TypeError(
                f"Tool {self.name!r} handler {self.handler!r} must be an async function (coroutinefunction)."
            )
        if not self.description:
            object.__setattr__(self, "description", self.handler.__doc__ or "")
        hints = get_type_hints(self.handler, include_extras=True)
        param_hints = {k: v for k, v in hints.items() if k != "return"}
        try:
            sig = inspect.signature(self.handler)
        except (ValueError, TypeError):
            sig = None
        fields: dict[str, tuple[Any, FieldInfo]] = {}
        for name, hint in param_hints.items():
            fi = get_field_info(hint) or FieldInfo()
            if sig is not None and name in sig.parameters:
                param = sig.parameters[name]
                if param.default is not inspect.Parameter.empty and fi.default is MISSING:
                    # Merge sig default into FieldInfo (covers StrictStr and plain defaults).
                    fi = dc_replace(fi, default=param.default)
            fields[name] = (hint, fi)
        param_fields = MappingProxyType(fields)
        accepts_var_kwargs = sig is not None and any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        schema_explicit = bool(self.schema)
        if not self.schema:
            object.__setattr__(self, "schema", MappingProxyType(build_tool_schema(self.handler, hints=param_hints)))
        # For handlers with an explicit schema: synthesise _fields from schema properties
        # so type validation, default injection, and kwarg filtering all use the schema.
        if schema_explicit:
            schema_props: dict[str, Any] = dict(self.schema).get("properties") or {}
            schema_fields: dict[str, tuple[Any, FieldInfo]] = {}
            for prop_name, prop_schema in schema_props.items():
                hint = hint_from_json_schema(prop_schema)
                default = prop_schema.get("default", MISSING)
                schema_fields[prop_name] = (hint, FieldInfo(default=default))
            if schema_fields:
                param_fields = MappingProxyType(schema_fields)
        object.__setattr__(self, "_fields", param_fields)
        object.__setattr__(self, "_accepts_var_kwargs", accepts_var_kwargs)
        object.__setattr__(self, "_schema_explicit", schema_explicit)
        if self.concurrency is not None:
            object.__setattr__(self, "_semaphore", asyncio.Semaphore(self.concurrency))

    @property
    def safety(self) -> Safety:
        """What this tool does to the world outside the process, as one value."""
        return Safety(read_only=self.read_only, destructive=self.destructive, idempotent=self.idempotent)

    def with_safety(self, safety: Safety) -> Tool[T]:
        """A copy of this tool whose effects are restated for the place it is used in.

        The handler and the tool class know the implementation. A caller can know more about
        the surroundings: a read-only filesystem makes a listing repeatable, and a sandbox
        makes a command harmless. That knowledge belongs to the caller, so it restates the
        effects here rather than guessing them at every call.
        """
        if safety.read_only and safety.destructive:
            raise ValueError(f"Tool {self.name!r} cannot be both read-only and destructive.")
        clone = dc_replace(self)
        for flag in ("read_only", "destructive", "idempotent"):
            object.__setattr__(clone, flag, getattr(safety, flag))
        return clone

    @asynccontextmanager
    async def _acquire(self) -> AsyncGenerator[None, None]:
        if self._semaphore is None:
            yield
            return
        async with self._semaphore:
            yield

    @property
    def input_schema(self) -> JSONSchema:
        return copy.deepcopy(dict(self.schema))

    @property
    def supports_streaming(self) -> bool:
        """Handler supports streaming if it exposes a ``.stream`` async-generator attribute."""
        return callable(getattr(self.handler, "stream", None))

    def format_stream_result(self, chunks: list[tuple[float, str, str]]) -> str:
        """Aggregate streamed chunks into the final tool result string.

        Handlers may attach a ``format_stream_result`` callable for structured
        output (e.g. shell log records). Defaults to text concatenation.
        """
        fn = getattr(self.handler, "format_stream_result", None)
        if callable(fn):
            result = fn(chunks)
            return result if isinstance(result, str) else str(result)
        return _default_format_stream_result(chunks)

    def _prepare_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Inject defaults, validate types, and strip extras per schema."""
        required_set: set[str] = set(self.schema.get("required", []))
        for name, (hint, fi) in self._fields.items():
            if name not in kwargs:
                if fi.default is not MISSING and name not in required_set:
                    kwargs[name] = fi.default
            else:
                kwargs[name] = _coerce_model_argument(kwargs[name], hint, strict=fi.strict)
                fi.validate(kwargs[name], name, hint)
        missing = [name for name in required_set if name not in kwargs]
        if missing:
            raise HandlerError(f"Missing required field(s): {', '.join(missing)}")
        if self._schema_explicit:
            schema_props = self.schema.get("properties")
            if schema_props is not None:
                kwargs = {k: v for k, v in kwargs.items() if k in schema_props}
        elif not self._accepts_var_kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k in self._fields}
        return kwargs

    async def __call__(self, **kwargs: Any) -> Any:
        async with self._acquire():
            try:
                kwargs = self._prepare_kwargs(kwargs)
            except HandlerError:
                raise
            except Exception as exc:
                raise HandlerError(str(exc)) from exc

            for guard in self.guards:
                try:
                    kwargs = await guard(self, **kwargs)
                except GuardError:
                    raise
                except Exception as exc:
                    raise GuardError(str(exc)) from exc

            try:
                if self._schema_explicit:
                    schema_props = self.schema.get("properties")
                    if schema_props is not None:
                        kwargs = {k: v for k, v in kwargs.items() if k in schema_props}
                elif not self._accepts_var_kwargs:
                    kwargs = {k: v for k, v in kwargs.items() if k in self._fields}
                token = CONTEXT.set(self.context)
                try:
                    return await self.handler(**kwargs)
                finally:
                    CONTEXT.reset(token)
            except HandlerError:
                raise
            except Exception as exc:
                raise HandlerError(str(exc)) from exc

    async def call_streaming(self, **kwargs: Any) -> AsyncGenerator[tuple[str, str], None]:
        """Execute handler, yielding ``(key, text)`` chunks for streaming output.

        Uses ``handler.stream(**kwargs)`` if the handler exposes one. Otherwise
        falls back to ``__call__()`` and yields the full result as a single
        ``("output", ...)`` chunk. Semaphore is held for the entire iteration.
        """
        async with self._acquire():
            try:
                kwargs = self._prepare_kwargs(kwargs)
            except HandlerError:
                raise
            except Exception as exc:
                raise HandlerError(str(exc)) from exc

            for guard in self.guards:
                try:
                    kwargs = await guard(self, **kwargs)
                except GuardError:
                    raise
                except Exception as exc:
                    raise GuardError(str(exc)) from exc

            if self._schema_explicit:
                schema_props = self.schema.get("properties")
                if schema_props is not None:
                    kwargs = {k: v for k, v in kwargs.items() if k in schema_props}
            elif not self._accepts_var_kwargs:
                kwargs = {k: v for k, v in kwargs.items() if k in self._fields}

            stream_fn = getattr(self.handler, "stream", None)
            token = CONTEXT.set(self.context)
            try:
                if callable(stream_fn):
                    async for chunk in stream_fn(**kwargs):
                        yield chunk
                else:
                    result = await self.handler(**kwargs)
                    if isinstance(result, str):
                        yield ("output", result)
                    else:
                        yield ("output", str(result))
            except HandlerError:
                raise
            except Exception as exc:
                raise HandlerError(str(exc)) from exc
            finally:
                CONTEXT.reset(token)


@dataclass(frozen=True, slots=True)
class ReadOnlyTool[T](Tool[T]):
    """A tool that changes nothing outside the process and can be repeated."""

    read_only: bool = field(init=False, default=True)
    idempotent: bool = field(init=False, default=True)


@dataclass(frozen=True, slots=True)
class DestructiveTool[T](Tool[T]):
    """A tool that can destroy or overwrite something, or spend a resource."""

    destructive: bool = field(init=False, default=True)
