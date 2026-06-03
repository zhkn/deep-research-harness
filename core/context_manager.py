"""Context management module to mitigate context rot.

上下文管理模块，缓解"上下文腐烂"问题。
"""

import logging
import re
from typing import List, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from core.token_utils import count_tokens

logger = logging.getLogger("DeepResearch")


class ContextManager:
    """分级上下文管理器

    实现上下文卸载、智能剪枝和按需检索策略。
    """

    def __init__(
        self,
        hot_size: int = 8,
        prune_threshold: float = 0.3,
        model_name: str = "gpt-4",
    ):
        """初始化上下文管理器

        Args:
            hot_size: 热数据大小（最近 N 条消息）
            prune_threshold: 剪枝阈值（相关性低于此值的消息将被移除）
            model_name: 模型名称（用于 token 计数）
        """
        self.hot_size = hot_size
        self.prune_threshold = prune_threshold
        self.model_name = model_name

        # 分级存储
        self.hot_context: List[BaseMessage] = []  # 热数据：最近 N 轮对话
        self.warm_context: List[BaseMessage] = []  # 温数据：重要工具调用结果
        self.cold_context: List[BaseMessage] = []  # 冷数据：历史记录摘要

    _MIXED_TOKEN_PATTERN = re.compile(
        r"[A-Za-z]+(?:[._:/-][A-Za-z0-9]+)*|\d+(?:\.\d+)?%?|[\u4e00-\u9fff]+"
    )
    _NUMERIC_TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)?%?")
    _BOUNDARY_SIGNAL_PATTERN = re.compile(
        r"争议|分歧|冲突|风险|挑战|不确定|缺失|延迟|下滑|"
        r"conflict|risk|challenge|uncertain|missing|delay|loss",
        re.IGNORECASE,
    )

    def manage_context(
        self,
        messages: List[BaseMessage],
        max_tokens: Optional[int] = None,
        current_query: Optional[str] = None,
    ) -> List[BaseMessage]:
        """管理上下文，确保不超过 token 限制

        Args:
            messages: 原始消息列表
            max_tokens: 最大 token 限制
            current_query: 当前查询（用于相关性剪枝）

        Returns:
            优化后的消息列表
        """
        if not messages:
            return []

        # Step 1: 分离系统消息（始终保留）
        system_messages = [msg for msg in messages if isinstance(msg, SystemMessage)]
        non_system_messages = [
            msg for msg in messages if not isinstance(msg, SystemMessage)
        ]

        # Step 2: 上下文卸载（保留最近 N 条消息）
        hot_messages = self._offload_context(non_system_messages)

        available_context_tokens = None
        if max_tokens:
            system_tokens = sum(
                count_tokens(str(msg.content), self.model_name)
                for msg in system_messages
            )
            available_context_tokens = max(0, max_tokens - system_tokens)

        # Step 3: 智能剪枝（如果提供了当前查询）
        if current_query and available_context_tokens:
            hot_messages = self._prune_context(
                hot_messages,
                current_query,
                available_context_tokens,
            )

        # Step 4: 如果仍然超限，强制截断
        if available_context_tokens is not None:
            if available_context_tokens <= 0:
                hot_messages = []
            else:
                hot_messages = self._truncate_to_token_limit(
                    hot_messages,
                    available_context_tokens,
                    reserve_for_system=False,
                )

        # 重新组合：系统消息 + 优化后的消息
        return system_messages + hot_messages

    def _offload_context(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """上下文卸载：将旧消息移至外部存储

        Args:
            messages: 消息列表

        Returns:
            保留在热存储中的消息
        """
        if len(messages) <= self.hot_size:
            self.hot_context = messages
            return messages

        # 保留最近 N 条消息
        hot_messages = messages[-self.hot_size :]

        # 将旧消息移至温/冷存储
        old_messages = messages[: -self.hot_size]
        self._archive_old_messages(old_messages)

        self.hot_context = hot_messages
        logger.debug(
            f"上下文卸载: 保留 {len(hot_messages)} 条热消息，归档 {len(old_messages)} 条旧消息"
        )
        return hot_messages

    def _archive_old_messages(self, messages: List[BaseMessage]):
        """归档旧消息到温/冷存储

        Args:
            messages: 待归档的消息列表
        """
        for msg in messages:
            # 重要的工具调用结果 -> 温存储
            if isinstance(msg, ToolMessage) and self._is_important_tool_result(msg):
                self.warm_context.append(msg)
            # 其他消息 -> 冷存储（可选：压缩后存储）
            else:
                self.cold_context.append(msg)

    @staticmethod
    def _is_important_tool_result(msg: ToolMessage) -> bool:
        """判断工具调用结果是否重要

        Args:
            msg: 工具消息

        Returns:
            True 如果是重要结果
        """
        # 长内容的搜索结果可能重要
        if msg.name in ["tavily_search", "web_search"] and len(str(msg.content)) > 500:
            return True

        return False

    @classmethod
    def _has_boundary_signal(cls, msg: BaseMessage) -> bool:
        """Keep counter-evidence / uncertainty context from being pruned too early."""
        return bool(cls._BOUNDARY_SIGNAL_PATTERN.search(str(msg.content or "")))

    def _prune_context(
        self, messages: List[BaseMessage], query: str, max_tokens: int
    ) -> List[BaseMessage]:
        """智能剪枝：只保留与当前查询相关的消息

        Args:
            messages: 消息列表
            query: 当前查询
            max_tokens: 最大 token 限制

        Returns:
            剪枝后的消息列表
        """
        if not messages:
            return []

        total_tokens = sum(
            count_tokens(str(msg.content), self.model_name) for msg in messages
        )
        if total_tokens <= max_tokens:
            return messages

        forced_keep_count = min(2, len(messages))
        forced_keep_ids = {id(msg) for msg in messages[-forced_keep_count:]}
        priority_keep_ids = {
            id(msg)
            for msg in messages
            if (
                isinstance(msg, ToolMessage)
                and self._is_important_tool_result(msg)
            )
            or self._has_boundary_signal(msg)
        }

        # 计算每条消息的相关性分数
        scored_messages = []
        total_messages = len(messages)

        for index, msg in enumerate(messages):
            relevance_score = self._score_message_relevance(
                msg,
                query,
                index,
                total_messages,
            )
            if id(msg) in forced_keep_ids:
                relevance_score = max(relevance_score, self.prune_threshold)
            if id(msg) in priority_keep_ids:
                relevance_score = max(relevance_score, self.prune_threshold + 0.08)
            scored_messages.append((msg, relevance_score, index))

        # 按相关性排序
        scored_messages.sort(key=lambda x: (x[1], x[2]), reverse=True)

        # 保留高相关性消息，直到达到 token 限制
        pruned_entries = []
        current_tokens = 0

        for msg, score, original_index in scored_messages:
            is_forced_keep = (
                id(msg) in forced_keep_ids or id(msg) in priority_keep_ids
            )
            if score < self.prune_threshold and not is_forced_keep:
                continue  # 跳过低相关性消息

            msg_tokens = count_tokens(str(msg.content), self.model_name)
            if current_tokens + msg_tokens > max_tokens:
                if is_forced_keep and max_tokens > current_tokens:
                    truncated_msg = self._truncate_message_content(
                        msg, max_tokens - current_tokens
                    )
                    pruned_entries.append((truncated_msg, original_index))
                    current_tokens = max_tokens
                continue

            pruned_entries.append((msg, original_index))
            current_tokens += msg_tokens

        if not pruned_entries:
            for original_index, msg in reversed(list(enumerate(messages))):
                msg_tokens = count_tokens(str(msg.content), self.model_name)
                if current_tokens + msg_tokens > max_tokens:
                    continue
                pruned_entries.append((msg, original_index))
                current_tokens += msg_tokens
                if current_tokens >= max_tokens:
                    break

        # 按原始顺序返回（保持对话连贯性）
        pruned_entries.sort(key=lambda item: item[1])
        pruned_messages = [item[0] for item in pruned_entries]

        logger.debug(
            f"智能剪枝: 从 {len(messages)} 条消息中保留 {len(pruned_messages)} 条高相关性消息"
        )
        return pruned_messages

    @classmethod
    def _tokenize_text(cls, text: str) -> List[str]:
        """对中英文混合文本做轻量分词。

        Lightweight tokenization for mixed Chinese/English/numeric text.
        """
        normalized = str(text or "").strip().lower()
        if not normalized:
            return []

        tokens: List[str] = []
        seen = set()
        for raw_token in cls._MIXED_TOKEN_PATTERN.findall(normalized):
            token = raw_token.strip()
            if not token:
                continue

            candidates = [token]
            if re.fullmatch(r"[\u4e00-\u9fff]+", token):
                # 使用 2-gram 近似中文词边界，避免 split() 完全失效。
                if len(token) >= 2:
                    candidates.extend(
                        token[i : i + 2] for i in range(0, len(token) - 1)
                    )
                if len(token) >= 3:
                    candidates.extend(
                        token[i : i + 3] for i in range(0, len(token) - 2)
                    )

            for candidate in candidates:
                value = candidate.strip()
                if not value or value in seen:
                    continue
                seen.add(value)
                tokens.append(value)

        return tokens

    @classmethod
    def _extract_numeric_tokens(cls, text: str) -> List[str]:
        normalized = str(text or "").strip().lower()
        if not normalized:
            return []
        return list(dict.fromkeys(cls._NUMERIC_TOKEN_PATTERN.findall(normalized)))

    @classmethod
    def _extract_entity_tokens(cls, tokens: List[str]) -> List[str]:
        entities = []
        for token in tokens:
            if token.isdigit():
                continue
            if re.fullmatch(r"[\u4e00-\u9fff]+", token):
                if len(token) >= 2:
                    entities.append(token)
                continue
            if len(token) >= 3 and any(char.isalpha() for char in token):
                entities.append(token)
        return list(dict.fromkeys(entities))

    def _score_message_relevance(
        self,
        msg: BaseMessage,
        query: str,
        index: int,
        total_messages: int,
    ) -> float:
        """计算消息与当前查询的相关性分数。

        Score message relevance with lexical overlap, entities, numbers, and recency.
        """
        content = str(msg.content or "")
        normalized_query = str(query or "").strip().lower()
        normalized_content = content.strip().lower()
        if not normalized_content:
            return 0.0

        query_tokens = set(self._tokenize_text(normalized_query))
        content_tokens = set(self._tokenize_text(normalized_content))
        query_numbers = set(self._extract_numeric_tokens(normalized_query))
        content_numbers = set(self._extract_numeric_tokens(normalized_content))
        query_entities = set(self._extract_entity_tokens(list(query_tokens)))
        content_entities = set(self._extract_entity_tokens(list(content_tokens)))

        lexical_overlap = (
            len(query_tokens & content_tokens) / max(len(query_tokens), 1)
            if query_tokens
            else 0.0
        )
        entity_overlap = (
            len(query_entities & content_entities) / max(len(query_entities), 1)
            if query_entities
            else lexical_overlap
        )
        numeric_overlap = (
            len(query_numbers & content_numbers) / max(len(query_numbers), 1)
            if query_numbers
            else 0.0
        )
        phrase_match = (
            1.0
            if normalized_query
            and len(normalized_query) >= 4
            and normalized_query in normalized_content
            else 0.0
        )
        recency_score = (
            (index + 1) / total_messages if total_messages > 0 else 0.0
        )

        relevance_score = (
            0.4 * lexical_overlap
            + 0.2 * entity_overlap
            + 0.15 * numeric_overlap
            + 0.1 * phrase_match
            + 0.15 * recency_score
        )

        if isinstance(msg, ToolMessage):
            relevance_score *= 1.15
        elif isinstance(msg, HumanMessage):
            relevance_score *= 1.08
        elif isinstance(msg, AIMessage):
            relevance_score *= 1.02

        return min(round(relevance_score, 4), 1.0)

    def _truncate_to_token_limit(
        self,
        messages: List[BaseMessage],
        max_tokens: int,
        reserve_for_system: bool = True,
    ) -> List[BaseMessage]:
        """强制截断消息以满足 token 限制

        Args:
            messages: 消息列表
            max_tokens: 最大 token 限制
            reserve_for_system: 是否为系统消息预留空间

        Returns:
            截断后的消息列表
        """
        if not messages:
            return []

        # 预留系统消息空间（估算 2000 tokens）
        available_tokens = max_tokens - (2000 if reserve_for_system else 0)

        truncated_messages = []
        current_tokens = 0

        # 从最新消息开始保留
        for msg in reversed(messages):
            msg_tokens = count_tokens(str(msg.content), self.model_name)

            if current_tokens + msg_tokens > available_tokens:
                # 如果是最后一条消息，尝试截断内容
                if not truncated_messages:
                    truncated_content = self._truncate_message_content(
                        msg, available_tokens
                    )
                    truncated_messages.append(truncated_content)
                break

            truncated_messages.append(msg)
            current_tokens += msg_tokens

        # 恢复原始顺序
        truncated_messages.reverse()

        logger.debug(
            f"强制截断: 从 {len(messages)} 条消息中保留 {len(truncated_messages)} 条，"
            f"总 tokens: {current_tokens}/{max_tokens}"
        )
        return truncated_messages

    def _truncate_message_content(
        self, msg: BaseMessage, max_tokens: int
    ) -> BaseMessage:
        """截断单条消息的内容

        Args:
            msg: 原始消息
            max_tokens: 最大 token 数

        Returns:
            截断后的消息
        """
        content = str(msg.content)
        words = content.split()

        # 估算：平均每个词 1.3 tokens
        max_words = int(max_tokens / 1.3)
        truncated_content = " ".join(words[:max_words]) + "... [truncated]"

        # 创建新消息（保持类型）
        if isinstance(msg, AIMessage):
            return AIMessage(content=truncated_content)
        elif isinstance(msg, HumanMessage):
            return HumanMessage(content=truncated_content)
        elif isinstance(msg, ToolMessage):
            return ToolMessage(
                content=truncated_content, name=msg.name, tool_call_id=msg.tool_call_id
            )
        else:
            return msg

    def retrieve_context(self, query: str, max_items: int = 5) -> List[BaseMessage]:
        """从冷存储中检索相关上下文

        Args:
            query: 查询字符串
            max_items: 最多检索的消息数量

        Returns:
            相关的历史消息
        """
        if not self.cold_context:
            return []

        scored_messages = []
        total_messages = len(self.cold_context)

        for index, msg in enumerate(self.cold_context):
            relevance_score = self._score_message_relevance(
                msg,
                query,
                index,
                total_messages,
            )
            scored_messages.append((msg, relevance_score))

        # 按相关性排序并返回 top-k
        scored_messages.sort(key=lambda x: x[1], reverse=True)
        return [msg for msg, _ in scored_messages[:max_items]]

    def get_context_summary(self) -> dict:
        """获取上下文管理统计信息

        Returns:
            统计信息字典
        """
        return {
            "hot_context_size": len(self.hot_context),
            "warm_context_size": len(self.warm_context),
            "cold_context_size": len(self.cold_context),
            "total_messages": len(self.hot_context)
            + len(self.warm_context)
            + len(self.cold_context),
        }


def optimize_researcher_context(
    messages: List[BaseMessage],
    max_tokens: int,
    current_query: Optional[str] = None,
    model_name: str = "gpt-4",
    hot_size: int = 8,
    prune_threshold: float = 0.3,
) -> List[BaseMessage]:
    """优化研究员上下文（便捷函数）

    Args:
        messages: 原始消息列表
        max_tokens: 最大 token 限制
        current_query: 当前查询
        model_name: 模型名称
        hot_size: 热上下文大小
        prune_threshold: 相关性阈值

    Returns:
        优化后的消息列表
    """
    manager = ContextManager(
        hot_size=hot_size,
        prune_threshold=prune_threshold,
        model_name=model_name,
    )
    return manager.manage_context(messages, max_tokens, current_query)
