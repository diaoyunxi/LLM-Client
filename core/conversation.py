"""
多轮对话管理模块
管理消息历史、上下文窗口、会话持久化

后续可扩展: 对话摘要功能 —— 当消息数超过阈值时, 自动调用 LLM 生成
历史对话摘要, 替换原始消息以节省 token 预算。当前版本仅做窗口截断。
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .backend import ChatMessage


@dataclass
class Message:
    """内部消息表示"""

    role: str
    content: str
    images: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    thinking: str = ""  # 模型思考过程（仅 assistant 消息）

    def to_chat_message(self) -> ChatMessage:
        return ChatMessage(
            role=self.role,
            content=self.content,
            images=self.images,
            tool_calls=self.metadata.get("tool_calls", []),
            tool_call_id=self.metadata.get("tool_call_id"),
            thinking=self.thinking,
        )

    @classmethod
    def from_chat_message(cls, msg: ChatMessage) -> "Message":
        return cls(
            role=msg.role,
            content=msg.content,
            images=msg.images,
            metadata={
                "tool_calls": msg.tool_calls,
                "tool_call_id": msg.tool_call_id,
            },
            thinking=msg.thinking,
        )


@dataclass
class Conversation:
    """对话会话"""

    id: str
    title: str = "新对话"
    messages: list[Message] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    model: str = ""
    system_prompt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    _auto_save_path: str | None = None

    def __post_init__(self):
        if not self.id:
            self.id = f"conv_{int(time.time() * 1000)}"

    def add_message(
        self, role: str, content: str, images: list[str] | None = None, thinking: str = "", **kwargs
    ) -> Message:
        """添加消息"""
        msg = Message(
            role=role,
            content=content,
            images=images or [],
            metadata=kwargs,
            thinking=thinking,
        )
        self.messages.append(msg)
        self.updated_at = time.time()
        self.auto_save()
        return msg

    def add_system_message(self, content: str) -> None:
        """设置系统提示词"""
        self.system_prompt = content
        # 如果第一条是 system，替换它
        if self.messages and self.messages[0].role == "system":
            self.messages[0].content = content
        else:
            self.messages.insert(0, Message(role="system", content=content))
        self.updated_at = time.time()
        self.auto_save()

    def get_context_messages(self, max_messages: int = 50) -> list[ChatMessage]:
        """
        获取用于发送给模型的消息列表
        包含 system prompt 和最近的消息
        """
        result = []
        # 优先加入 system prompt
        if self.system_prompt:
            result.append(ChatMessage(role="system", content=self.system_prompt))

        # 取最近的消息
        recent = self.messages[-max_messages:] if len(self.messages) > max_messages else self.messages
        # 窗口边界可能落在 assistant(tool_calls) 与其 tool 回复之间：此时发给
        # OpenAI 兼容端点的第一条消息是孤立 tool 消息，服务端会因找不到前置
        # tool_calls 而拒绝请求。跳过开头连续的 tool 消息，保持上下文可提交。
        while recent and recent[0].role == "tool":
            recent = recent[1:]
        for msg in recent:
            # 跳过已经被 system_prompt 覆盖的原始 system 消息
            if msg.role == "system" and self.system_prompt and msg is self.messages[0]:
                continue
            result.append(msg.to_chat_message())
        return result

    def clear(self) -> None:
        """清空对话历史"""
        self.messages.clear()
        self.updated_at = time.time()
        self.auto_save()

    def estimate_tokens(self) -> int:
        """
        估算当前对话的 token 数量 (简单估算)

        估算规则:
        - 中文按字符数计算 (每个中文字符约 1-2 token)
        - 英文按空格分词数计算 (每个单词约 1-2 token)
        - 混合文本中分别统计中文字符和英文单词

        Returns:
            估算的 token 数
        """
        total = 0
        for msg in self.messages:
            text = msg.content or ""
            if not text:
                continue
            # 统计中文字符数
            chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
            # 去除中文后按空格分词统计英文单词数
            non_chinese = re.sub(r"[\u4e00-\u9fff]", " ", text)
            english_words = len(non_chinese.split())
            # 中文约 1.5 token/字, 英文约 1.5 token/词
            total += int(chinese_chars * 1.5 + english_words * 1.5)
        # 加上 system prompt 的 token
        if self.system_prompt:
            chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", self.system_prompt))
            non_chinese = re.sub(r"[\u4e00-\u9fff]", " ", self.system_prompt)
            english_words = len(non_chinese.split())
            total += int(chinese_chars * 1.5 + english_words * 1.5)
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "images": m.images,
                    "timestamp": m.timestamp,
                    "metadata": m.metadata,
                    "thinking": m.thinking,
                }
                for m in self.messages
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model": self.model,
            "system_prompt": self.system_prompt,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Conversation":
        conv = cls(
            id=data.get("id", ""),
            title=data.get("title", "新对话"),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            model=data.get("model", ""),
            system_prompt=data.get("system_prompt", ""),
            metadata=data.get("metadata", {}),
        )
        for m in data.get("messages", []):
            # 跳过格式不完整的消息，防止单条损坏消息导致整个对话加载失败
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                continue
            conv.messages.append(
                Message(
                    role=m["role"],
                    content=m["content"],
                    images=m.get("images", []),
                    timestamp=m.get("timestamp", time.time()),
                    metadata=m.get("metadata", {}),
                    thinking=m.get("thinking", ""),
                )
            )
        return conv

    def save(self, filepath: str) -> None:
        """保存对话到文件（原子写入防止数据损坏）

        使用临时文件 + os.replace 原子替换，防止写入过程中断
        （崩溃/断电）导致文件被截断或损坏 (CWE-682)。
        """
        import tempfile

        dir_name = os.path.dirname(os.path.abspath(filepath))
        os.makedirs(dir_name, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(suffix=".tmp", dir=dir_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, filepath)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def set_auto_save_path(self, path: str) -> None:
        """设置自动保存路径，设置后每次 add_message 会自动保存"""
        self._auto_save_path = path

    def auto_save(self) -> None:
        """如果设置了自动保存路径，则保存到该路径"""
        if self._auto_save_path:
            try:
                self.save(self._auto_save_path)
            except Exception:
                pass  # 静默失败，不影响主流程

    @classmethod
    def load(cls, filepath: str) -> "Conversation":
        """从文件加载对话"""
        with open(filepath, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
