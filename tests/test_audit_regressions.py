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
    assert calls[0]["function"]["arguments"] == {"expression": "1+2"}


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
    """原生与文本调用参数不同时，必须执行原生那一个，且只执行一次"""

    class HybridBackend(FakeBackend):
        def __init__(self):
            self.n = 0

        def chat(self, **kwargs):
            self.n += 1
            if self.n > 1:
                yield StreamChunk(content="完成")
                return
            yield StreamChunk(
                content='{"tool": "calculator", "parameters": {"expression": "100+200"}}',
                tool_calls=[{"function": {"name": "calculator", "arguments": {"expression": "1+2"}}}],
            )

    loader = make_loader()
    conv = Conversation(id="t")
    agent = make_agent(backend=HybridBackend(), conversation=conv, loader=loader)
    text = "".join(c.content for c in agent.run("q", stream=True))
    tool_msgs = [m for m in conv.messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert json.loads(tool_msgs[0].content)["output"]["result"] == 3
    assert "300" not in text
    assert '[工具调用] calculator: {"expression": "1+2"}' in text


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
    # 与声明类型不符的 default 必须拒绝发布，不能退化成字符串/False 兜底
    assert _parse_default("oops", "integer") is None
    assert _parse_default("maybe", "boolean") is None
    assert _parse_default("nope", "number") is None
    assert _parse_default("oops", "array") is None
    assert _parse_default("oops", "object") is None
    assert _parse_default('"1,2"', "array") is None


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


# ---------------------------------------------------------------- AI 评审意见回归


class _SseResp:
    def __init__(self, lines):
        self.lines = lines
        self.status_code = 200

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self.lines)


def _sse(events):
    return [f"data: {json.dumps(e)}".encode() for e in events] + [b"data: [DONE]"]


def _openai_delta(*, tool_calls=None, content="", finish_reason=None):
    return {
        "choices": [
            {
                "delta": {"tool_calls": tool_calls} if tool_calls else {"content": content},
                "finish_reason": finish_reason,
            }
        ]
    }


def test_openai_stream_accumulates_fragmented_tool_calls(monkeypatch):
    """跨多个 SSE 事件的分片必须拼成一个完整调用，且只发一次"""
    lines = _sse(
        [
            _openai_delta(
                tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "calculator", "arguments": ""}}]
            ),
            _openai_delta(tool_calls=[{"index": 0, "function": {"arguments": '{"expression": '}}]),
            _openai_delta(tool_calls=[{"index": 0, "function": {"arguments": '"1+2"}'}}]),
            _openai_delta(content="稍等", finish_reason="tool_calls"),
        ]
    )
    monkeypatch.setattr("core.backend.requests.post", lambda *a, **k: _SseResp(lines))
    backend = OpenAIBackend(base_url="http://fake/v1")
    chunks = list(backend.chat(model="m", messages=[], stream=True))
    emitted = [c for ch in chunks for c in ch.tool_calls]
    assert len(emitted) == 1, "分片不能在到达时就被当作完整调用发出"
    assert emitted[0]["id"] == "call_1"
    assert emitted[0]["function"] == {"name": "calculator", "arguments": {"expression": "1+2"}}
    assert "稍等" in "".join(ch.content for ch in chunks)


def test_openai_stream_rejects_huge_index(monkeypatch):
    lines = _sse(
        [
            _openai_delta(tool_calls=[{"index": 10**9, "function": {"name": "calculator", "arguments": "{}"}}]),
            _openai_delta(finish_reason="tool_calls"),
        ]
    )
    monkeypatch.setattr("core.backend.requests.post", lambda *a, **k: _SseResp(lines))
    backend = OpenAIBackend(base_url="http://fake/v1")
    chunks = list(backend.chat(model="m", messages=[], stream=True))
    assert [c for ch in chunks for c in ch.tool_calls] == []
    for bad in (-1, True, "7", None, 1.5):
        bad_lines = _sse([_openai_delta(tool_calls=[{"index": bad, "function": {"name": "x", "arguments": "{}"}}])])
        monkeypatch.setattr("core.backend.requests.post", lambda *a, _lines=bad_lines, **k: _SseResp(_lines))
        assert [c for ch in list(backend.chat(model="m", messages=[], stream=True)) for c in ch.tool_calls] == []


def test_llamacpp_stream_accumulates_fragmented_tool_calls(monkeypatch):
    lines = _sse(
        [
            _openai_delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "calculator"}}]),
            _openai_delta(tool_calls=[{"index": 0, "function": {"arguments": '{"expression": "2+3"}'}}]),
            _openai_delta(finish_reason="tool_calls"),
        ]
    )
    monkeypatch.setattr("core.backend.requests.post", lambda *a, **k: _SseResp(lines))
    backend = LlamaCppBackend(host="localhost", port=1)
    chunks = list(backend.chat(model="m", messages=[], stream=True))
    emitted = [c for ch in chunks for c in ch.tool_calls]
    assert len(emitted) == 1
    assert emitted[0]["function"]["arguments"] == {"expression": "2+3"}


def test_assistant_history_keeps_native_tool_calls():
    """assistant 历史条目必须带 tool_calls，OpenAI 转换时才不会丢调用上下文"""

    class B(FakeBackend):
        def __init__(self):
            self.n = 0

        def chat(self, **kwargs):
            self.n += 1
            if self.n > 1:
                yield StreamChunk(content="完成")
                return
            yield StreamChunk(
                tool_calls=[{"id": "call_9", "function": {"name": "calculator", "arguments": {"expression": "1+2"}}}]
            )

    conv = Conversation(id="t")
    agent = make_agent(backend=B(), conversation=conv)
    list(agent.run("q", stream=True))
    assistant = next(m for m in conv.messages if m.role == "assistant")
    assert assistant.metadata.get("tool_calls")
    assert assistant.metadata["tool_calls"][0]["id"] == "call_9"
    converted = OpenAIBackend(base_url="http://fake/v1")._convert_messages(conv.get_context_messages())
    with_calls = [m for m in converted if m.get("tool_calls")]
    assert len(with_calls) == 1
    assert with_calls[0]["tool_calls"][0]["id"] == "call_9"
    replies = [m for m in converted if m["role"] == "tool"]
    assert replies and replies[0]["tool_call_id"] == "call_9"


def test_tool_result_persisted_before_yield():
    """消费者在工具结果 chunk 处停止，副作用结果仍必须已在历史里"""

    class B(FakeBackend):
        def chat(self, **kwargs):
            yield StreamChunk(tool_calls=[{"function": {"name": "calculator", "arguments": {"expression": "1+2"}}}])

    conv = Conversation(id="t")
    agent = make_agent(backend=B(), conversation=conv)
    gen = agent.run("q", stream=True)
    for chunk in gen:
        if "[工具结果]" in (chunk.content or ""):
            break
    assert [m for m in conv.messages if m.role == "tool"], "结果未落历史，后续回合会重复执行"
    assert json.loads(next(m for m in conv.messages if m.role == "tool").content)["output"]["result"] == 3


def test_canonical_args_dedups_nested_key_order():
    a = make_agent()
    text = (
        '{"tool": "echo", "parameters": {"a": {"x": 1, "y": 2}}}{"tool": "echo", "parameters": {"a": {"y": 2, "x": 1}}}'
    )
    assert len(a._extract_tool_calls(text)) == 1


def test_non_stream_assistant_history_keeps_tool_calls():
    class B(FakeBackend):
        def chat_complete(self, **kwargs):
            return {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "c7", "function": {"name": "calculator", "arguments": {"expression": "2+2"}}}
                    ],
                }
            }

    conv = Conversation(id="t")
    agent = make_agent(backend=B(), conversation=conv)
    list(agent.run("q", stream=False))
    assistant = next(m for m in conv.messages if m.role == "assistant")
    assert assistant.metadata["tool_calls"][0]["id"] == "c7"


def _write_tool(tmp_path, body):
    p = tmp_path / "t.py"
    p.write_text('"""\nTOOL_NAME: demo\nTOOL_PARAMETERS:\n' + body + '\n"""\n', encoding="utf-8")
    return parse_tool_from_file(str(p))


def test_default_before_type_uses_final_type(tmp_path):
    tool = _write_tool(tmp_path, "    count:\n        default: 7\n        type: integer\n")
    assert tool.to_ollama_format()["function"]["parameters"]["properties"]["count"]["default"] == 7
    assert isinstance(tool.parameters["count"].default, int)


def test_malformed_typed_default_is_not_published(tmp_path):
    tool = _write_tool(tmp_path, "    count:\n        type: integer\n        default: oops\n")
    assert "default" not in tool.to_ollama_format()["function"]["parameters"]["properties"]["count"]
    tool2 = _write_tool(tmp_path, "    flag:\n        type: boolean\n        default: maybe\n")
    assert "default" not in tool2.to_ollama_format()["function"]["parameters"]["properties"]["flag"]


def test_shell_exec_rejects_shell_launching_options():
    from tools import shell_exec

    for cmd in (
        "find . -exec sh -c 'id' \\;",
        "find . -execdir rm {} \\;",
        "find . -delete",
        "xargs sh",
        "env sh -c id",
        "ls sh",
    ):
        ok, _ = shell_exec._check_whitelist(cmd)
        assert ok is False, cmd
    assert shell_exec.run("find . -exec sh -c 'id' \\;")["success"] is False
    assert shell_exec.run("xargs echo hi")["success"] is False


def test_shell_exec_side_effects_require_explicit_approval(tmp_path):
    from tools import shell_exec

    out = shell_exec.run("mkdir newdir", working_dir=str(tmp_path))
    assert out["success"] is False and "批准" in out["error"]
    assert not (tmp_path / "newdir").exists()
    ok = shell_exec.run("mkdir newdir", working_dir=str(tmp_path), approved=True)
    assert ok["success"] is True
    assert (tmp_path / "newdir").is_dir()
    # 只读命令无需批准
    assert shell_exec.run("seq 1 2")["success"] is True
