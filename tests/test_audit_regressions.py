"""审查回归用例：流式原生工具调用、内联 JSON 解析、工具 schema default 类型、后端响应规范化。

运行：pytest tests/test_audit_regressions.py -q
"""

import json
import sys
from pathlib import Path

# 将项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from core.agent import AgentLoop
from core.backend import (
    ChatMessage,
    LlamaCppBackend,
    OllamaBackend,
    OpenAIBackend,
    StreamChunk,
)
from core.conversation import Conversation
from core.tools.loader import ToolLoader
from core.tools.parser import parse_tool_from_file

ROOT = Path(__file__).resolve().parent.parent


class FakeBackend:
    """只返回固定响应，供 AgentLoop 构造使用"""

    def chat(self, **kwargs):
        return iter([])

    def chat_complete(self, **kwargs):
        return {"message": {"content": ""}}


class FakeConversation:
    def __init__(self):
        self.messages = []

    def add_message(self, role, content, **kwargs):
        self.messages.append({"role": role, "content": content, **kwargs})

    def get_context_messages(self):
        return []


class FakeClient:
    """模拟 ollama 客户端的流式原生工具调用"""

    def __init__(self, host=None):
        self.host = host
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) > 1:
            yield {"message": {"role": "assistant", "content": "答案是 3"}}
            return
        yield {"message": {"role": "assistant", "content": ""}}
        yield {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "1+2"}}}],
            }
        }

    def list(self):
        return {"models": []}


def make_loader():
    loader = ToolLoader()
    loader.add_tools_dir(str(ROOT / "tools"))
    loader.load_all()
    return loader


def make_agent(backend=None, conversation=None, loader=None):
    return AgentLoop(
        backend=backend or FakeBackend(),
        conversation=conversation or Conversation(id="t"),
        tool_loader=loader or make_loader(),
        model="fake",
    )


# ---------------------------------------------------------------- 流式原生工具调用


def test_stream_chunk_has_tool_calls_field():
    assert "tool_calls" in StreamChunk.__dataclass_fields__
    assert StreamChunk().tool_calls == []
    # 各实例不共享可变默认值
    a, b = StreamChunk(), StreamChunk()
    a.tool_calls.append({"name": "x"})
    assert b.tool_calls == []


def test_ollama_stream_emits_native_tool_calls():
    backend = OllamaBackend(host="localhost", port=11434)
    backend.client = FakeClient()
    chunks = list(backend.chat(model="fake", messages=[], stream=True))
    calls = [c for ch in chunks for c in ch.tool_calls]
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "calculator"


def test_streaming_agent_executes_native_tool_calls():
    """主链路：真实 OllamaBackend + 真实 AgentLoop + 真实 ToolLoader 的假客户端"""
    loader = make_loader()
    backend = OllamaBackend(host="localhost", port=11434)
    backend.client = FakeClient()
    conv = Conversation(id="repro")
    agent = make_agent(backend=backend, conversation=conv, loader=loader)
    chunks = list(agent.run("请算 1+2", stream=True))
    text = "".join(c.content for c in chunks)
    tool_msgs = [m for m in conv.messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert json.loads(tool_msgs[0].content)["output"]["result"] == 3
    assert "[工具结果]" in text
    assert "答案是 3" in text
    assert "已达到最大迭代次数" not in text


def test_normalize_native_calls_dict_and_object():
    class ToolCall:
        function = type("Fn", (), {"name": "calculator", "arguments": {"expression": "2+3"}})()
        id = "call_1"

    out = AgentLoop._normalize_native_calls(
        [
            {"function": {"name": "a", "arguments": '{"x": 1}'}, "id": "d1"},
            ToolCall(),
            {"function": {"name": "b", "arguments": "not json"}},
            {"function": {"name": "c", "arguments": [1, 2]}},
            {"function": {"name": "", "arguments": {}}},
        ]
    )
    assert [c["name"] for c in out] == ["a", "calculator", "b", "c"]
    assert out[0]["arguments"] == {"x": 1}
    assert out[1]["id"] == "call_1"
    assert out[2]["arguments"] == {"input": "not json"}
    assert out[3]["arguments"] == {"input": [1, 2]}


def test_stream_native_calls_take_precedence_over_text():
    """同一调用同时出现在原生 tool_calls 与文本时应去重，原生优先"""

    class HybridBackend(FakeBackend):
        def __init__(self):
            self.n = 0

        def chat(self, **kwargs):
            self.n += 1
            if self.n > 1:
                yield StreamChunk(content="完成")
                return
            yield StreamChunk(
                content='{"tool": "calculator", "parameters": {"expression": "1+2"}}',
                tool_calls=[{"function": {"name": "calculator", "arguments": {"expression": "1+2"}}}],
            )

    loader = make_loader()
    conv = Conversation(id="t")
    agent = make_agent(backend=HybridBackend(), conversation=conv, loader=loader)
    list(agent.run("q", stream=True))
    tool_msgs = [m for m in conv.messages if m.role == "tool"]
    assert len(tool_msgs) == 1


# ---------------------------------------------------------------- 内联 JSON 解析


def test_inline_json_braces_inside_strings():
    a = make_agent()
    cases = [
        ('{"tool": "echo", "parameters": {"msg": "}"}}', {"msg": "}"}),
        ('{"tool": "echo", "parameters": {"msg": "{"}}', {"msg": "{"}),
        ('{"tool": "echo", "parameters": {"expr": "{1+2}"}}', {"expr": "{1+2}"}),
        ('{"tool": "echo", "parameters": {"a": "x", "b": {"c": 1}}}', {"a": "x", "b": {"c": 1}}),
        ('{"tool": "echo", "parameters": {"q": "\\"}"}}', {"q": '"}'}),
    ]
    for text, args in cases:
        calls = a._extract_tool_calls(text)
        assert len(calls) == 1, text
        assert calls[0]["arguments"] == args, text


def test_inline_json_still_supported():
    a = make_agent()
    calls = a._extract_tool_calls('请调用 {"tool": "web_search", "parameters": {"query": "test"}} 搜索')
    assert len(calls) == 1
    assert calls[0]["name"] == "web_search"


def test_malformed_inline_json_ignored():
    a = make_agent()
    assert a._extract_tool_calls('{"tool": "echo", "parameters": {') == []
    assert a._extract_tool_calls("普通文本") == []


# ---------------------------------------------------------------- 工具 default 类型


def test_typed_defaults_in_schema():
    expected = {
        "tools/shell_exec.py": {
            "timeout": ("integer", 30),
            "max_output": ("integer", 10000),
            "working_dir": ("string", "."),
        },
        "tools/web_search.py": {"max_results": ("integer", 5)},
        "tools/datetime_tool.py": {"format": ("string", "iso"), "timezone": ("string", "Asia/Shanghai")},
    }
    for rel, params in expected.items():
        tool = parse_tool_from_file(str(ROOT / rel))
        schema = tool.to_ollama_format()["function"]["parameters"]["properties"]
        for name, (ptype, value) in params.items():
            assert schema[name]["type"] == ptype
            assert schema[name]["default"] == value
            assert isinstance(schema[name]["default"], type(value))


def test_schema_default_passes_validation():
    tool = parse_tool_from_file(str(ROOT / "tools/web_search.py"))
    default = tool.to_ollama_format()["function"]["parameters"]["properties"]["max_results"]["default"]
    ok, err = tool.validate_args({"query": "x", "max_results": default})
    assert ok is True, err


def test_parse_default_fallback():
    from core.tools.parser import _parse_default

    assert _parse_default("7", "integer") == 7
    assert _parse_default("1.5", "number") == 1.5
    assert _parse_default("yes", "boolean") is True
    assert _parse_default('"iso"', "string") == "iso"
    assert _parse_default("[1, 2]", "array") == [1, 2]
    assert _parse_default("oops", "integer") == "oops"


# ---------------------------------------------------------------- 后端 chat_complete 规范化


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _openai_response():
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": '{"expression": "1+2"}'},
                        }
                    ],
                }
            }
        ]
    }


@pytest.mark.parametrize(
    "backend_factory, is_openai",
    [
        (lambda: OpenAIBackend(base_url="https://example.invalid/v1", api_key="k"), True),
        (lambda: LlamaCppBackend(host="localhost", port=8080), False),
    ],
)
def test_chat_complete_normalizes_response(backend_factory, is_openai):
    backend = backend_factory()
    backend._request_with_retry = lambda func, *a, **kw: _Resp(_openai_response())
    if not is_openai:
        # LlamaCppBackend 直接调用 requests.post，这里替换掉网络层
        import core.backend

        original = core.backend.requests.post
        core.backend.requests.post = lambda *a, **kw: _Resp(_openai_response())
        try:
            result = backend.chat_complete(model="m", messages=[])
        finally:
            core.backend.requests.post = original
    else:
        result = backend.chat_complete(model="m", messages=[])
    assert "message" in result
    args = result["message"]["tool_calls"][0]["function"]["arguments"]
    assert args == {"expression": "1+2"}
    # 交给真实 ToolLoader 不再抛 TypeError
    res = make_loader().execute("calculator", args)
    assert res["success"] is True
    assert res["output"]["result"] == 3


def test_openai_chat_complete_bad_json_arguments():
    backend = OpenAIBackend(base_url="https://example.invalid/v1", api_key="k")
    data = _openai_response()
    data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "not json"
    backend._request_with_retry = lambda func, *a, **kw: _Resp(data)
    result = backend.chat_complete(model="m", messages=[])
    assert result["message"]["tool_calls"][0]["function"]["arguments"] == {"input": "not json"}


def test_backend_convert_messages_keeps_tool_call_id():
    backend = OpenAIBackend(base_url="https://example.invalid/v1", api_key="k")
    out = backend._convert_messages([ChatMessage(role="tool", content="ok", tool_call_id="call_1")])
    assert out[0]["tool_call_id"] == "call_1"
