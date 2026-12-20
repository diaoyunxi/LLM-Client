"""上下文窗口截断不应产生孤立的 tool 消息。

python3 -m pytest tests/test_context_window.py -q
"""

from __future__ import annotations

import sys
import types

# core.backend 依赖 ollama；本用例只测消息窗口逻辑，用占位模块避免安装运行时依赖。
sys.modules.setdefault("ollama", types.ModuleType("ollama"))

from core.conversation import Conversation  # noqa: E402


def _make_conversation():
    conv = Conversation(id="ctx-window-test")
    conv.add_message(
        "assistant",
        "",
        tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": {}}}],
    )
    conv.add_message("tool", '{"result": 1}', tool_call_id="call_1", name="calculator")
    # 让 50 条窗口的边界恰好落在 assistant 与 tool 之间
    for i in range(49):
        conv.add_message("user", f"msg {i}")
    return conv


def test_window_does_not_start_with_orphan_tool_message():
    msgs = _make_conversation().get_context_messages()
    assert msgs
    assert msgs[0].role != "tool"
    assert not any(m.role == "tool" and m.tool_call_id == "call_1" for m in msgs)
    assert len(msgs) == 49


def test_window_keeps_full_tool_call_pair_when_both_inside():
    conv = Conversation(id="ctx-window-pair")
    conv.add_message("user", "hi")
    conv.add_message(
        "assistant",
        "",
        tool_calls=[{"id": "call_2", "type": "function", "function": {"name": "calculator", "arguments": {}}}],
    )
    conv.add_message("tool", '{"result": 2}', tool_call_id="call_2", name="calculator")
    msgs = conv.get_context_messages()
    assert [m.role for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[1].tool_calls
    assert msgs[2].tool_call_id == "call_2"


def test_system_prompt_is_still_prepended():
    conv = _make_conversation()
    conv.add_system_message("you are helpful")
    msgs = conv.get_context_messages()
    assert msgs[0].role == "system"
    assert msgs[0].content == "you are helpful"
    assert not any(m.role == "tool" for m in msgs)
