"""工具调用解析健壮性：畸形 JSON 不应打断智能体循环。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.agent import AgentLoop


def _loop() -> AgentLoop:
    return AgentLoop.__new__(AgentLoop)


def test_code_block_with_non_object_json_is_ignored():
    agent = _loop()
    for raw in ("123", "true", '"tool"', "null", "[\"tool\", 1]", "[1, 2]"):
        content = f"```json\n{raw}\n```"
        assert agent._extract_tool_calls(content) == []


def test_code_block_with_object_still_parses():
    agent = _loop()
    content = '```tool\n{"tool": "calculator", "parameters": {"expr": "1+1"}}\n```'
    assert agent._extract_tool_calls(content) == [
        {"name": "calculator", "arguments": {"expr": "1+1"}}
    ]


def test_arguments_are_always_dict():
    agent = _loop()
    cases = [
        '```json\n{"tool": "x", "parameters": [1, 2]}\n```',
        '<tool name="x">123</tool>',
        '<tool name="x">["a", "b"]</tool>',
    ]
    for content in cases:
        calls = agent._extract_tool_calls(content)
        assert len(calls) == 1
        assert isinstance(calls[0]["arguments"], dict)


def test_normalize_tool_call_wraps_non_dict_arguments():
    agent = _loop()
    assert agent._normalize_tool_call({"tool": "x", "arguments": [1]}) == {
        "name": "x", "arguments": {"input": [1]}
    }
    assert agent._normalize_tool_call({"name": "x", "params": 42}) == {
        "name": "x", "arguments": {"input": 42}
    }
