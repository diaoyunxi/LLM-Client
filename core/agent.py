"""
智能体循环模块
实现多轮对话中的工具调用解析与自动执行
"""

import json
import logging
import re
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any

from .backend import Backend, StreamChunk
from .conversation import Conversation
from .tools.loader import ToolLoader

logger = logging.getLogger("agent")


@dataclass
class AgentStep:
    """智能体执行步骤"""

    step_type: str  # "think" / "tool_call" / "tool_result" / "respond"
    content: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    tool_result: Any = None
    tool_error: str = ""


class AgentLoop:
    """
    智能体循环
    管理对话流程，自动检测并执行工具调用
    """

    def __init__(
        self,
        backend: Backend,
        conversation: Conversation,
        tool_loader: ToolLoader,
        model: str = "",
        max_iterations: int = 10,
        temperature: float = 0.7,
        think: bool = False,
    ):
        self.backend = backend
        self.conversation = conversation
        self.tool_loader = tool_loader
        self.model = model
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.think = think
        self.step_callbacks: list[Callable[[AgentStep], None]] = []

    def add_step_callback(self, callback: Callable[[AgentStep], None]) -> None:
        """添加步骤回调，用于界面更新"""
        self.step_callbacks.append(callback)

    def _notify_step(self, step: AgentStep) -> None:
        """通知所有回调"""
        for cb in self.step_callbacks:
            try:
                cb(step)
            except Exception as e:
                logger.warning("步骤回调执行失败 (step_type=%s, tool=%s): %s", step.step_type, step.tool_name, e)

    def _extract_tool_calls(self, content: str) -> list[dict[str, Any]]:
        """
        从模型回复中提取工具调用
        支持多种格式：
        1. Ollama 原生格式（已在外部解析）
        2. JSON 格式: {"tool": "name", "parameters": {...}}
        3. XML 格式: <tool name="...">...</tool>
        4. Markdown 代码块: ```tool\n{...}\n```
        """
        tool_calls = []

        # 尝试匹配 Markdown 代码块中的 JSON
        code_block_pattern = r"```(?:json|tool)?\s*\n(.*?)\n```"
        for match in re.finditer(code_block_pattern, content, re.DOTALL):
            try:
                data = json.loads(match.group(1).strip())
                if "tool" in data or "name" in data:
                    tool_calls.append(self._normalize_tool_call(data))
            except json.JSONDecodeError:
                pass

        # 尝试匹配内联 JSON 对象（支持嵌套大括号，如 parameters: {...}）
        # 使用大括号计数代替 [^}]*，以正确处理嵌套参数对象
        for m in re.finditer(r'\{\s*"(?:tool|name)"\s*:', content):
            start = m.start()
            depth = 0
            i = start
            in_string = False
            escaped = False
            while i < len(content):
                c = content[i]
                if in_string:
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == '"':
                        in_string = False
                elif c == '"':
                    in_string = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = content[start : i + 1]
                        try:
                            data = json.loads(candidate)
                            if "tool" in data or "name" in data:
                                tool_calls.append(self._normalize_tool_call(data))
                        except json.JSONDecodeError:
                            pass
                        break
                i += 1

        # 尝试匹配 XML 格式
        xml_pattern = r'<tool\s+name="([^"]+)"[^>]*>(.*?)</tool>'
        for match in re.finditer(xml_pattern, content, re.DOTALL):
            tool_name = match.group(1)
            try:
                args = json.loads(match.group(2).strip())
            except Exception:
                args = {"content": match.group(2).strip()}
            tool_calls.append({"name": tool_name, "arguments": args})

        # Deduplicate tool calls to prevent the same call from being matched
        # by multiple patterns (code block + inline JSON + XML)
        seen = set()
        unique_calls = []
        for tc in tool_calls:
            key = (tc.get("name", ""), str(sorted(tc.get("arguments", {}).items())))
            if key not in seen:
                seen.add(key)
                unique_calls.append(tc)
        return unique_calls

    @staticmethod
    def _normalize_native_calls(calls: list[Any]) -> list[dict[str, Any]]:
        """把后端的原生 tool_calls（dict 或 ollama Message.ToolCall 对象）统一成执行格式"""
        normalized = []
        for call in calls:
            if isinstance(call, dict):
                fn = call.get("function") or {}
                name = fn.get("name", "") or call.get("name", "")
                args = fn.get("arguments", call.get("arguments", {}))
                call_id = call.get("id", "")
            else:
                fn = getattr(call, "function", None)
                name = getattr(fn, "name", "") or ""
                args = getattr(fn, "arguments", {}) or {}
                call_id = getattr(call, "id", "") or ""
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args else {}
                except (json.JSONDecodeError, TypeError):
                    args = {"input": args}
            if not isinstance(args, dict):
                args = {"input": args}
            if name:
                normalized.append({"id": call_id, "name": name, "arguments": args})
        return normalized

    def _normalize_tool_call(self, data: dict[str, Any]) -> dict[str, Any]:
        """规范化工具调用格式"""
        name = data.get("tool") or data.get("name") or (data.get("function") or {}).get("name", "")
        args = data.get("parameters") or data.get("arguments") or data.get("params") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"input": args}
        return {"name": name, "arguments": args}

    def _has_tool_calls(self, content: str) -> bool:
        """检查回复中是否包含工具调用"""
        return len(self._extract_tool_calls(content)) > 0

    def run(
        self,
        user_input: str,
        images: list[str] | None = None,
        stream: bool = True,
    ) -> Generator[StreamChunk, None, None]:
        """
        运行智能体循环
        返回 StreamChunk 生成器，区分 thinking 和 content
        如果检测到工具调用，自动执行并继续对话
        """
        # 添加用户消息
        self.conversation.add_message("user", user_input, images=images or [])

        iteration = 0
        while iteration < self.max_iterations:
            iteration += 1

            # 获取上下文
            messages = self.conversation.get_context_messages()
            tools = self.tool_loader.get_tool_definitions()

            # 调用模型: 统一使用流式或非流式, 不在流式输出后重新请求
            if stream:
                # 流式输出: 逐字产生回复
                full_response = ""
                full_thinking = ""
                native_tool_calls = []
                in_thinking = False

                for chunk in self.backend.chat(
                    model=self.model,
                    messages=messages,
                    tools=tools if tools else None,
                    stream=True,
                    temperature=self.temperature,
                    think=self.think,
                ):
                    # 收集思考内容
                    if chunk.thinking:
                        full_thinking += chunk.thinking
                        if not in_thinking:
                            in_thinking = True
                        yield StreamChunk(thinking=chunk.thinking)
                    # 收集正式回复
                    if chunk.content:
                        full_response += chunk.content
                        if in_thinking:
                            in_thinking = False
                        yield StreamChunk(content=chunk.content)
                    # 收集后端原生的流式工具调用（此前被丢弃，流式模式工具调用全部失效）
                    if chunk.tool_calls:
                        native_tool_calls.extend(self._normalize_native_calls(chunk.tool_calls))

                # 从流式输出文本中提取工具调用 (不再发起非流式重请求)
                tool_calls = self._extract_tool_calls(full_response)
                # 原生调用优先；文本调用作为无法产生原生 tool_calls 的后端的降级方案
                if native_tool_calls:
                    tool_calls = native_tool_calls + [
                        tc
                        for tc in tool_calls
                        if (tc.get("name"), str(sorted(tc.get("arguments", {}).items())))
                        not in {(c.get("name"), str(sorted(c.get("arguments", {}).items()))) for c in native_tool_calls}
                    ]

                self.conversation.add_message("assistant", full_response, thinking=full_thinking)

                if not tool_calls:
                    # 没有工具调用，对话结束
                    break

                # 执行工具调用
                for tc in tool_calls:
                    tool_text = f"\n[工具调用] {tc['name']}: {json.dumps(tc['arguments'], ensure_ascii=False)}\n"
                    yield StreamChunk(content=tool_text)
                    self._notify_step(
                        AgentStep(
                            step_type="tool_call",
                            tool_name=tc["name"],
                            tool_args=tc["arguments"],
                        )
                    )

                    result = self.tool_loader.execute(tc["name"], tc["arguments"])

                    if result["success"]:
                        output = result["output"]
                        if isinstance(output, str):
                            result_text = output
                        else:
                            try:
                                result_text = json.dumps(output, ensure_ascii=False, default=str)
                            except (TypeError, ValueError):
                                result_text = str(output)
                        yield StreamChunk(content=f"[工具结果] {result_text}\n")
                        self._notify_step(
                            AgentStep(
                                step_type="tool_result",
                                tool_name=tc["name"],
                                tool_result=result["output"],
                            )
                        )
                    else:
                        yield StreamChunk(content=f"[工具错误] {result['error']}\n")
                        self._notify_step(
                            AgentStep(
                                step_type="tool_result",
                                tool_name=tc["name"],
                                tool_error=result["error"],
                            )
                        )

                    # 添加工具结果到对话
                    self.conversation.add_message(
                        "tool", json.dumps(result, ensure_ascii=False), tool_call_id=tc.get("id", ""), name=tc["name"]
                    )

            else:
                # 非流式（后续迭代或不需要流式）
                response = self.backend.chat_complete(
                    model=self.model,
                    messages=messages,
                    tools=tools if tools else None,
                    temperature=self.temperature,
                    think=self.think,
                )

                if "error" in response:
                    error_msg = f"[错误] {response['error']}"
                    self.conversation.add_message("assistant", error_msg)
                    yield StreamChunk(content=error_msg)
                    break

                msg = response.get("message", {})
                content = msg.get("content", "")
                thinking_content = msg.get("thinking", "")
                native_tool_calls = msg.get("tool_calls", [])

                self.conversation.add_message("assistant", content, thinking=thinking_content)

                # 输出思考内容
                if thinking_content:
                    yield StreamChunk(thinking=thinking_content)

                # 始终输出模型的文本回复（不论是否有工具调用）
                # 修复：非流式模式下，模型同时返回文本和工具调用时，文本不会被输出给用户
                if content:
                    yield StreamChunk(content=content)

                if not native_tool_calls and not self._has_tool_calls(content):
                    break

                # 提取工具调用
                tool_calls = self._normalize_native_calls(native_tool_calls)
                if not tool_calls:
                    tool_calls = self._extract_tool_calls(content)

                for tc in tool_calls:
                    yield StreamChunk(content=f"\n[工具调用] {tc['name']}\n")
                    result = self.tool_loader.execute(tc["name"], tc["arguments"])
                    result_text = json.dumps(result, ensure_ascii=False)
                    yield StreamChunk(content=f"[工具结果] {result_text}\n")

                    self.conversation.add_message("tool", result_text, tool_call_id=tc.get("id", ""), name=tc["name"])

        if iteration >= self.max_iterations:
            yield StreamChunk(content="\n[系统] 已达到最大迭代次数，对话终止。\n")
