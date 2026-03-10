"""
Memory Strategy Module — defines all tunable memory management strategies.
Each strategy is parameterized and can be adjusted by the auto-optimizer.
"""
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class MemoryItem:
    """一条记忆"""
    id: str
    content: str  # 记忆内容
    created_at: float  # 创建时间戳
    last_accessed_at: float  # 最后访问时间戳
    access_count: int = 0  # 被检索到的次数
    importance: float = 0.5  # 重要性评分 0-1
    emotional_intensity: float = 0.0  # 情感强度 0-1
    embedding: Optional[List[float]] = None  # 向量嵌入
    source_type: str = "conversation"  # 来源类型
    decay_score: float = 1.0  # 当前衰减分数
    reinforcement_count: int = 0  # 被强化的次数
    tags: List[str] = field(default_factory=list)
    is_abstraction: bool = False  # 是否是从多条记忆抽象出来的
    source_memory_ids: List[str] = field(default_factory=list)  # 如果是抽象记忆，来源记忆的ID

    def to_dict(self):
        return {
            "id": self.id,
            "content": self.content,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "importance": self.importance,
            "emotional_intensity": self.emotional_intensity,
            "source_type": self.source_type,
            "decay_score": self.decay_score,
            "reinforcement_count": self.reinforcement_count,
            "tags": self.tags,
            "is_abstraction": self.is_abstraction,
        }


@dataclass
class StrategyParams:
    """一组完整的记忆策略参数"""
    # 时间衰减
    decay_type: str = "exponential"
    decay_half_life_hours: float = 72

    # 强化
    reinforce_on_access: bool = True
    reinforce_multiplier: float = 1.5
    repeat_boost: bool = True

    # 合并/蒸馏
    consolidation_enabled: bool = True
    consolidation_similarity_threshold: float = 0.85
    consolidation_strategy: str = "merge_summary"
    abstraction_enabled: bool = True
    abstraction_min_count: int = 3

    # 检索
    retrieval_top_k: int = 5
    weight_semantic: float = 0.4
    weight_recency: float = 0.2
    weight_importance: float = 0.25
    weight_access_freq: float = 0.15

    # 重要性
    importance_scorer: str = "hybrid"
    emotional_weight: float = 0.1

    # 容量
    max_memories: int = 200
    eviction_policy: str = "lowest_score"

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class DecayCalculator:
    """遗忘曲线计算器"""

    @staticmethod
    def calculate(decay_type: str, hours_elapsed: float, half_life: float,
                  reinforcement_count: int = 0) -> float:
        """
        计算记忆衰减后的分数
        reinforcement_count 会延长有效半衰期（模拟间隔重复效应）
        """
        # 间隔重复效应：每次强化，等效半衰期增加
        effective_half_life = half_life * (1 + 0.5 * reinforcement_count)

        if decay_type == "none":
            return 1.0
        elif decay_type == "exponential":
            # 艾宾浩斯遗忘曲线的指数近似
            return math.pow(0.5, hours_elapsed / effective_half_life)
        elif decay_type == "power_law":
            # 幂律遗忘（更符合长期记忆研究）
            if hours_elapsed <= 0:
                return 1.0
            return 1.0 / (1 + math.pow(hours_elapsed / effective_half_life, 0.8))
        elif decay_type == "step":
            # 阶梯式遗忘（短期记忆 → 长期记忆的简化模型）
            if hours_elapsed < effective_half_life * 0.1:
                return 1.0  # 短期内完全记得
            elif hours_elapsed < effective_half_life:
                return 0.7
            elif hours_elapsed < effective_half_life * 3:
                return 0.4
            else:
                return 0.1
        else:
            return 1.0


class ImportanceScorer:
    """记忆重要性评估器"""

    @staticmethod
    async def score_by_keyword(content: str) -> float:
        """基于关键词的快速重要性评估"""
        high_importance_signals = [
            "喜欢", "讨厌", "名字是", "生日", "住在", "工作是",
            "prefer", "name is", "birthday", "live in", "work at",
            "重要", "记住", "always", "never", "password", "密码",
            "目标", "goal", "deadline", "截止", "allergic", "过敏",
        ]
        medium_importance_signals = [
            "通常", "一般", "often", "usually", "sometimes",
            "习惯", "habit", "routine", "每天", "每周",
        ]
        content_lower = content.lower()
        score = 0.3  # 基础分

        for signal in high_importance_signals:
            if signal in content_lower:
                score += 0.15
        for signal in medium_importance_signals:
            if signal in content_lower:
                score += 0.08

        return min(score, 1.0)

    @staticmethod
    async def score_by_llm(content: str, llm_client) -> float:
        """使用 LLM 评估记忆重要性"""
        prompt = f"""Rate the importance of remembering this information about a user on a scale of 0.0 to 1.0.

Information: "{content}"

Scoring guide:
- 0.9-1.0: Critical personal info (name, identity, strong preferences, allergies, goals)
- 0.7-0.8: Important preferences and habits (work style, communication preferences)
- 0.4-0.6: Useful context (recent topics, mentioned projects, casual preferences)
- 0.1-0.3: Trivial or temporary info (weather chat, one-time mentions)

Respond with ONLY a number between 0.0 and 1.0."""

        try:
            response = await llm_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=10,
            )
            score = float(response.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return 0.5

    @staticmethod
    async def score_hybrid(content: str, llm_client=None) -> float:
        """混合评估：先用关键词快速筛，高不确定性的再用 LLM"""
        keyword_score = await ImportanceScorer.score_by_keyword(content)
        # 如果关键词评分很明确（很高或很低），直接用
        if keyword_score >= 0.7 or keyword_score <= 0.2:
            return keyword_score
        # 不确定的，用 LLM 精评
        if llm_client:
            return await ImportanceScorer.score_by_llm(content, llm_client)
        return keyword_score


class EmotionalAnalyzer:
    """情感强度分析（简化版）"""

    EMOTIONAL_WORDS = {
        "high": ["love", "hate", "amazing", "terrible", "excited", "angry", "afraid",
                 "爱", "恨", "太棒了", "糟糕", "兴奋", "生气", "害怕", "感动", "崩溃"],
        "medium": ["like", "dislike", "happy", "sad", "worried", "surprised",
                   "喜欢", "不喜欢", "开心", "难过", "担心", "惊讶"],
        "low": ["okay", "fine", "alright", "还行", "一般", "可以"],
    }

    @staticmethod
    def analyze(content: str) -> float:
        content_lower = content.lower()
        score = 0.0
        for word in EmotionalAnalyzer.EMOTIONAL_WORDS["high"]:
            if word in content_lower:
                score = max(score, 0.8)
        for word in EmotionalAnalyzer.EMOTIONAL_WORDS["medium"]:
            if word in content_lower:
                score = max(score, 0.5)
        for word in EmotionalAnalyzer.EMOTIONAL_WORDS["low"]:
            if word in content_lower:
                score = max(score, 0.2)
        return score
