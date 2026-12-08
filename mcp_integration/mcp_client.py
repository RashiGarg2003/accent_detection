"""MCP client for schema-guided utility selection and invocation."""
from __future__ import annotations

import anyio
import builtins
import json
import sys
from pathlib import Path
from typing import Any, Literal

from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, Field, TypeAdapter, create_model

from common.exceptions import (
    AccentModelError,
    AudioError,
    DownloadError,
    InvalidURLError,
    LLMError,
    PipelineError,
    TranscriptionError,
)
from configuration.settings import ROOT

_ERROR_PREFIX = "__mcp_utility_error__:"
_SERVER = StdioServerParameters(
    command=sys.executable,
    args=["-m", "mcp_integration.mcp_server"],
    cwd=str(ROOT),
)
_ERROR_TYPES = {
    f"{error_type.__module__}.{error_type.__qualname__}": error_type
    for error_type in (
        AccentModelError,
        AudioError,
        DownloadError,
        InvalidURLError,
        LLMError,
        PipelineError,
        TranscriptionError,
    )
}


def _encode_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return _encode_value({key: getattr(value, key) for key in value.__dataclass_fields__})
    if isinstance(value, dict):
        return {key: _encode_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(item) for item in value]
    return value


def _selection_model(tool_names: list[str]) -> type[BaseModel]:
    tool_name_type = Literal.__getitem__(tuple(tool_names))
    return create_model(
        "MCPToolSelection",
        tool_name=(tool_name_type, Field(description="The selected MCP tool name.")),
    )


def _accepts_arguments(tool, arguments: dict[str, Any]) -> bool:
    properties = tool.input_schema.get("properties", {})
    required = set(tool.input_schema.get("required", []))
    return set(arguments).issubset(properties) and required.issubset(arguments)


def _decode_tool_error(result) -> None:
    text = "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )
    marker = text.find(_ERROR_PREFIX)
    if marker < 0:
        raise RuntimeError(text or "The MCP utility call failed.")

    try:
        payload = json.loads(text[marker + len(_ERROR_PREFIX):])
    except (TypeError, ValueError) as exc:
        raise RuntimeError("The MCP utility returned an invalid error response.") from exc

    error_type = payload.get("type", "")
    message = payload.get("message", "The MCP utility call failed.")
    if error_type.startswith("builtins."):
        exception_class = getattr(builtins, error_type.partition(".")[2], RuntimeError)
        if not isinstance(exception_class, type) or not issubclass(exception_class, Exception):
            exception_class = RuntimeError
        raise exception_class(message)

    exception_class = _ERROR_TYPES.get(error_type)
    if exception_class is not None:
        raise exception_class(message, code=payload.get("code"))
    raise RuntimeError(message)


def _decode_result(result, return_type: Any) -> Any:
    if result.is_error:
        _decode_tool_error(result)

    structured = result.structured_content
    if isinstance(structured, dict) and "result" in structured:
        value = structured["result"]
    elif return_type is type(None):
        value = None
    else:
        text = next(
            (block.text for block in result.content if isinstance(block, TextContent)),
            None,
        )
        if text is None:
            raise RuntimeError("The MCP utility returned no result.")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
    return TypeAdapter(return_type).validate_python(value)


async def _list_tools():
    async with Client(_SERVER) as client:
        result = await client.list_tools()
        return result.tools


async def _invoke_tool(
    name: str,
    arguments: dict[str, Any],
) -> tuple[CallToolResult | None, Exception | None]:
    result = None
    failure = None
    async with Client(_SERVER) as client:
        try:
            available = await client.list_tools()
        except Exception as exc:
            failure = exc
        else:
            tool = next((item for item in available.tools if item.name == name), None)
            if tool is None:
                failure = LookupError(f"Unknown MCP utility: {name}")
            else:
                try:
                    result = await client.call_tool(name, _encode_value(arguments))
                except Exception as exc:
                    failure = exc
    return result, failure


async def _select_and_invoke(
    llm,
    intent: str,
    arguments: dict[str, Any],
) -> tuple[CallToolResult | None, Exception | None]:
    result = None
    failure = None
    async with Client(_SERVER) as client:
        try:
            available = (await client.list_tools()).tools
        except Exception as exc:
            failure = exc
            available = []

        compatible = [
            tool for tool in available if _accepts_arguments(tool, arguments)
        ]
        if failure is None and not available:
            failure = RuntimeError("The MCP server did not advertise any tools.")
        elif failure is None and not compatible:
            failure = ValueError(
                "No advertised MCP tool schema matches the supplied arguments."
            )

        if failure is None:
            compatible_by_name = {tool.name: tool for tool in compatible}
            selection_model = _selection_model(list(compatible_by_name))
            tool_context = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in compatible_by_name.values()
            ]
            try:
                selection = llm.chat_json(
                    "Choose the single MCP tool whose description and input schema best match "
                    "the requested operation. Return only its exact name in the required schema. "
                    "Do not invent tools or change the supplied argument values.",
                    json.dumps(
                        {
                            "requested_operation": intent,
                            "available_tools": tool_context,
                            "provided_arguments": _encode_value(arguments),
                        },
                        ensure_ascii=False,
                    ),
                    selection_model,
                )
            except Exception as exc:
                failure = exc

        if failure is None:
            tool = compatible_by_name.get(selection.tool_name)
            if tool is None:
                failure = ValueError("The model returned a choice not advertised by the MCP server.")
            else:
                try:
                    result = await client.call_tool(
                        tool.name,
                        _encode_value(arguments),
                    )
                except Exception as exc:
                    failure = exc
    return result, failure


def list_tools():
    """List tools advertised by the separately running MCP server."""
    return anyio.run(_list_tools)


def invoke_tool(name: str, arguments: dict[str, Any], return_type: Any = Any) -> Any:
    """List and invoke an explicitly addressed tool through the MCP transport."""
    result, failure = anyio.run(_invoke_tool, name, arguments)
    if failure is not None:
        raise failure
    if result is None:
        raise RuntimeError("The MCP server returned no tool result.")
    return _decode_result(result, return_type)


def invoke_for_task(llm, intent: str, arguments: dict[str, Any], return_type: Any = Any) -> Any:
    """Ask the local model to select a tool from its schemas, then invoke it."""
    result, failure = anyio.run(_select_and_invoke, llm, intent, arguments)
    if failure is not None:
        raise failure
    if result is None:
        raise RuntimeError("The MCP server returned no tool result.")
    return _decode_result(result, return_type)
