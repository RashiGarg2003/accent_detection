import json
from pathlib import Path

import pytest

from common.exceptions import AudioError
from mcp_integration import mcp_client


def test_stdio_server_advertises_described_typed_tools():
    tools = mcp_client.list_tools()

    assert tools
    for tool in tools:
        assert tool.description
        assert tool.input_schema["type"] == "object"
        assert set(tool.input_schema.get("required", [])) <= set(
            tool.input_schema["properties"]
        )


def test_model_selects_from_advertised_schemas_and_client_invokes():
    class SchemaSelectingLLM:
        def chat_json(self, system, user, model_cls, temperature=None):
            request = json.loads(user)
            arguments = set(request["provided_arguments"])
            assert request["available_tools"]
            assert all(
                arguments.issubset(tool["input_schema"]["properties"])
                and set(tool["input_schema"].get("required", [])).issubset(arguments)
                for tool in request["available_tools"]
            )
            return model_cls(tool_name=request["available_tools"][0]["name"])

    result = mcp_client.invoke_for_task(
        SchemaSelectingLLM(),
        "Measure acoustic properties from an audio file.",
        {"wav_path": "missing.wav", "segments": None},
        dict,
    )

    assert result["available"] is False


def test_stdio_round_trips_paths_and_preserves_utility_errors(speech_like_wav, tmp_path):
    extracted = mcp_client.invoke_tool(
        "extract_audio",
        {
            "src": speech_like_wav,
            "dst": tmp_path / "extracted.wav",
            "max_seconds": 2,
        },
        Path,
    )
    duration = mcp_client.invoke_tool("audio_duration", {"path": extracted}, float)

    assert extracted.is_file()
    assert 0 < duration <= 2.1
    with pytest.raises(AudioError, match="Cannot read the converted audio"):
        mcp_client.invoke_tool("audio_duration", {"path": tmp_path / "missing.wav"}, float)
